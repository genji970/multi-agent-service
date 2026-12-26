"""Bounded planning, parallel execution and review for one independent run."""

import asyncio
import json
import operator
import time
from contextlib import nullcontext
from typing import Annotated, TypedDict
from uuid import uuid4

from langgraph.graph import END, START, StateGraph
from langgraph.types import Send
from pydantic import BaseModel, Field, TypeAdapter, ValidationError

from . import prompt
from .mcp_tools import worker_tools
from .reviewer import Review, ReviewerAgent
from .settings import settings
from .runtime import AgentConfig, AgentRuntime
from .tools import ToolExecutor, create_default_registry


class Task(BaseModel):
    title: str = Field(min_length=1, max_length=180)
    role: str = Field(min_length=1, max_length=60)
    instruction: str = Field(min_length=1, max_length=2000)
    after: list[int] = Field(default_factory=list, max_length=5)


class WorkflowState(TypedDict, total=False):
    goal: str
    plan: list[Task]
    outputs: Annotated[dict[int, str], operator.or_]
    draft: str
    draft_index: int
    review: Review
    revisions: int


def parse_plan(raw: str):
    tasks = TypeAdapter(list[Task]).validate_json(raw, strict=True)
    if not 2 <= len(tasks) <= 5:
        raise ValueError("Expected 2–5 tasks")
    for i, task in enumerate(tasks, 1):
        if any(n < 1 or n >= i for n in task.after):
            raise ValueError("Invalid dependency")
    return tasks


def fresh(goal, mode, model):
    return {
        "id": uuid4().hex,
        "goal": goal,
        "mode": mode,
        "model": model,
        "created": time.time(),
        "status": "queued",
        "nodes": [],
        "tokens": 0,
        "result": "",
        "error": "",
        "review": None,
    }


SAMPLE = [
    Task(
        title="Analyze the goal", role="Analyst", instruction="Define success criteria"
    ),
    Task(
        title="Review constraints", role="Analyst", instruction="Identify constraints"
    ),
    Task(
        title="Sequence the tasks",
        role="Planner",
        instruction="Determine the execution order",
        after=[1, 2],
    ),
]


async def ignore_snapshot(run):
    pass


async def execute(run, save=ignore_snapshot, gateway=None):
    demo = run["mode"] == "demo"
    executor = ToolExecutor(create_default_registry())
    slots = asyncio.Semaphore(settings.MAX_PARALLEL_TASKS)
    nodes = run["nodes"]
    goal = run["goal"]

    def node(title, role, after):
        n = {
            "title": title,
            "role": role,
            "after": after,
            "status": "queued",
            "output": "",
            "tokens": 0,
        }
        nodes.append(n)
        return n

    async def ask(n, system, payload, example, parse=None, *, tools=None):
        async with slots:
            n["status"] = "running"
            await save(run)
            try:
                for attempt in range(2 if parse else 1):
                    if demo:
                        await asyncio.sleep(0.35)
                        answer = example
                    else:
                        instructions = system + "\n" + prompt.COMMON
                        if attempt:
                            instructions += "\n" + prompt.FORMAT_RETRY
                        agent = AgentRuntime(
                            gateway,
                            tools or executor,
                            AgentConfig(n["role"], instructions),
                        )
                        response = await agent.run(
                            json.dumps(dict(goal=goal, **payload), ensure_ascii=False)
                        )
                        run["tokens"] += response.total_tokens
                        n["tokens"] += response.total_tokens
                        if response.tool_results:
                            n["tools"] = [
                                {"name": t.name, "success": t.success}
                                for t in response.tool_results
                            ]
                        answer = response.content
                    try:
                        result = parse(answer) if parse else answer
                        break
                    except (ValueError, ValidationError):
                        if attempt:
                            raise
                n.update(status="done", output=answer)
                return result
            except Exception:
                n["status"] = "failed"
                raise
            finally:
                await save(run)

    async def planner(state):
        plan = await ask(
            node("Create a plan", "Planner", []),
            prompt.PLANNER
            + "\n"
            + prompt.AVAILABLE_TOOLS
            + ", ".join(workers.registry.list_tools()),
            {},
            json.dumps([t.model_dump() for t in SAMPLE], ensure_ascii=False),
            parse_plan,
        )
        for task in plan:
            node(task.title, task.role, task.after or [0])
        await save(run)

        return {"plan": plan}

    def dispatch(state):
        outputs = state["outputs"]
        if len(outputs) == len(state["plan"]):
            return "writer"
        return [
            Send(
                "worker",
                {
                    "index": i,
                    "task": task,
                    "dependencies": [outputs[d][:6000] for d in task.after],
                },
            )
            for i, task in enumerate(state["plan"], 1)
            if i not in outputs and all(d in outputs for d in task.after)
        ]

    async def worker(job):
        i, task = job["index"], job["task"]
        output = await ask(
            nodes[i],
            prompt.WORKER,
            {"task": task.model_dump(), "dependencies": job["dependencies"]},
            f"Demo · {task.instruction}\nThis example uses no model calls.",
            tools=workers,
        )
        return {"outputs": {i: output}}

    async def writer(state):
        work = {
            str(i): [task.title, state["outputs"][i][:8000]]
            for i, task in enumerate(state["plan"], 1)
        }
        draft = await ask(
            node("Combine results", "Writer", list(range(1, len(work) + 1))),
            prompt.WRITER,
            {"work": work},
            f"Demo complete · {goal}\n\nTwo initial tasks finished. Their results informed the follow-up task and final review. Choose Live model to generate an answer.",
        )
        return {"draft": draft, "draft_index": len(nodes) - 1}

    def after_review(state):
        review = state["review"]
        run["review"] = review.model_dump()
        if review.passed or state["revisions"] >= settings.MAX_REVISIONS:
            return END
        return "revise"

    async def revise(state):
        draft = await ask(
            node("Apply feedback", "Writer", [len(nodes) - 1]),
            prompt.REVISION,
            {"draft": state["draft"][:20000], "feedback": state["review"].feedback},
            "",
        )
        return {
            "draft": draft,
            "draft_index": len(nodes) - 1,
            "revisions": state["revisions"] + 1,
        }

    graph = StateGraph(WorkflowState)
    graph.add_node("planner", planner)
    graph.add_node("worker", worker)
    graph.add_node("join", lambda state: {})
    graph.add_node("writer", writer)
    graph.add_node("reviewer", ReviewerAgent(ask, node))
    graph.add_node("revise", revise)
    graph.add_edge(START, "planner")
    graph.add_conditional_edges("planner", dispatch, ["worker", "writer"])
    graph.add_edge("worker", "join")
    graph.add_conditional_edges("join", dispatch, ["worker", "writer"])
    graph.add_edge("writer", "reviewer")
    graph.add_conditional_edges("reviewer", after_review, ["revise", END])
    graph.add_edge("revise", "reviewer")

    run["status"] = "running"
    try:
        async with (
            asyncio.timeout(settings.RUN_TIMEOUT_SECONDS),
            nullcontext(executor) if demo else worker_tools() as workers,
        ):
            result = await graph.compile().ainvoke(
                {"goal": goal, "outputs": {}, "revisions": 0},
                config={"recursion_limit": 20 + 2 * settings.MAX_REVISIONS},
            )
            run.update(
                result=result["draft"],
                status="done" if result["review"].passed else "needs_review",
            )
    except asyncio.CancelledError:
        run["status"] = "cancelled"
        raise
    except Exception as exc:  # noqa: BLE001 - persist all run failures
        run.update(
            status="failed",
            error=f"{type(exc).__name__} · Check the model settings and each task's response format.",
        )
    finally:
        for n in nodes:
            if n["status"] in ("queued", "running"):
                n["status"] = "cancelled"
        await save(run)
