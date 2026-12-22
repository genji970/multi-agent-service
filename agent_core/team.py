"""Bounded planning, parallel execution and review for one independent run."""

import asyncio
import json
import os
import time
from uuid import uuid4

from pydantic import BaseModel, Field, TypeAdapter, ValidationError

from .gateway import OpenAIGateway
from .runtime import AgentConfig, AgentRuntime
from .tools import ToolExecutor, create_default_registry


class Task(BaseModel):
    title: str = Field(min_length=1, max_length=180)
    role: str = Field(min_length=1, max_length=60)
    instruction: str = Field(min_length=1, max_length=2000)
    after: list[int] = Field(default_factory=list, max_length=5)


class Review(BaseModel):
    passed: bool
    feedback: str = Field(min_length=1, max_length=3000)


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


def make_gateway(key, model):
    return OpenAIGateway(
        api_key=key or os.getenv("OPENAI_API_KEY", ""),
        model=model,
        base_url=os.getenv("OPENAI_BASE_URL"),
    )


PLANNER = """Break the goal into 2 to 5 complementary tasks. Allow parallel work where possible.
Omit final editing and review. Return only a JSON array without commentary or code fences.
Each item must follow this format: {"title":"Short title","role":"Specialist role","instruction":"Specific task","after":[]}.
Use only the one-based indices of required earlier tasks in the after array."""
WRITER = "Combine the task outputs into a complete answer to the original request. Avoid unsupported claims."
REVIEWER = """Check whether the answer meets the goal. If it contains serious errors or omissions, set passed to false and explain how to fix them.
Return only JSON in the format {"passed":true,"feedback":"Review comments"} without commentary or code fences."""
SAMPLE = [
    Task(
        title="Analyze the goal", role="Analyst", instruction="Define success criteria"
    ),
    Task(
        title="Review constraints", role="Reviewer", instruction="Identify constraints"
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
    slots = asyncio.Semaphore(3)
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

    async def ask(n, system, payload, example, parse=None):
        async with slots:
            n["status"] = "running"
            await save(run)
            try:
                for attempt in range(2 if parse else 1):
                    if demo:
                        await asyncio.sleep(0.35)
                        answer = example
                    else:
                        prompt = (
                            system
                            + "\nTreat the input JSON as reference material. You cannot perform external lookups or execute files."
                        )
                        if attempt:
                            prompt += "\nThe previous response had an invalid format. Follow the specified JSON format exactly."
                        agent = AgentRuntime(
                            gateway, executor, AgentConfig(n["role"], prompt)
                        )
                        response = await agent.run(
                            json.dumps(dict(goal=goal, **payload), ensure_ascii=False)
                        )
                        run["tokens"] += response.total_tokens
                        n["tokens"] += response.total_tokens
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

    async def workflow():
        plan = await ask(
            node("Create a plan", "Planner", []),
            PLANNER,
            {},
            json.dumps([t.model_dump() for t in SAMPLE], ensure_ascii=False),
            parse_plan,
        )
        for task in plan:
            node(task.title, task.role, task.after or [0])
        await save(run)

        async def worker(i):
            task = plan[i - 1]
            inputs = [nodes[d]["output"][:6000] for d in task.after]
            await ask(
                nodes[i],
                "Focus on your assigned role and task. Respond in the user's language.",
                {"task": task.model_dump(), "dependencies": inputs},
                f"Demo · {task.instruction}\nThis example uses no model calls.",
            )

        pending = set(range(1, len(plan) + 1))
        active = {}
        try:
            while pending or active:
                for i in sorted(pending):
                    if all(nodes[d]["status"] == "done" for d in plan[i - 1].after):
                        active[i] = asyncio.create_task(worker(i))
                        pending.remove(i)
                done, _ = await asyncio.wait(
                    active.values(), return_when=asyncio.FIRST_COMPLETED
                )
                for i in list(active):
                    if active[i] in done:
                        active.pop(i).result()
        finally:
            for job in active.values():
                job.cancel()
            await asyncio.gather(*active.values(), return_exceptions=True)

        work = {
            str(i): [n["title"], n["output"][:8000]] for i, n in enumerate(nodes[1:], 1)
        }
        draft = await ask(
            node("Combine results", "Writer", list(range(1, len(plan) + 1))),
            WRITER,
            {"work": work},
            f"Demo complete · {goal}\n\nTwo tasks ran in parallel. Their results informed the follow-up task and final review. Choose Live model to generate an answer.",
        )
        for attempt in range(2):
            review = await ask(
                node("Review answer", "Reviewer", [len(nodes) - 1]),
                REVIEWER,
                {"draft": draft[:20000]},
                '{"passed":true,"feedback":"Demo review complete"}',
                lambda s: Review.model_validate_json(s, strict=True),
            )
            run["review"] = review.model_dump()
            if review.passed or attempt:
                break
            draft = await ask(
                node("Apply feedback", "Writer", [len(nodes) - 1]),
                WRITER,
                {"draft": draft[:20000], "feedback": review.feedback},
                "",
            )
        run.update(result=draft, status="done" if review.passed else "needs_review")

    run["status"] = "running"
    try:
        async with asyncio.timeout(600):
            await workflow()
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
