import asyncio
import json
import os
import time
import unittest
from unittest.mock import AsyncMock, patch

from fastapi.testclient import TestClient

from agent_core import prompt
from agent_core.api import app
from agent_core.settings import settings
from agent_core.gateway import ModelResponse, TokenUsage, ToolCall
from agent_core.runtime import AgentConfig, AgentRuntime, StepLimitExceeded
from agent_core.team import execute, fresh, parse_plan
from agent_core.tools import ToolDefinition, ToolExecutor, create_default_registry

PLAN = json.dumps(
    [{"title": str(i), "role": "analyst", "instruction": "Analyze"} for i in range(2)]
)


def reply(text):
    return ModelResponse("fake", text, usage=TokenUsage(2, 3))


class Core(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.registry = create_default_registry()
        self.gateway = AsyncMock()
        self.agent = AgentRuntime(self.gateway, ToolExecutor(self.registry))

    async def test_empty_registry(self):
        self.assertEqual(self.registry.list_tools(), [])
        self.assertFalse(
            (
                await self.agent.tool_executor.execute(ToolCall("id", "add", "{}"))
            ).success
        )

    async def test_tools(self):
        self.registry.register(
            ToolDefinition("lookup", "test", {"type": "object"}, lambda: "ok")
        )
        call = ToolCall("id", "lookup", "{}")
        denied = ToolExecutor(self.registry, set())
        self.assertFalse((await denied.execute(call)).success)
        self.gateway.generate.side_effect = [
            ModelResponse("fake", None, [call]),
            reply("ok"),
        ]
        result = await self.agent.run("lookup")
        self.assertEqual(result.tool_results[0].result, "ok")
        self.assertEqual(
            self.gateway.generate.await_args.kwargs["messages"][-1]["tool_call_id"],
            "id",
        )

    async def test_limit(self):
        self.agent.config = AgentConfig(max_steps=1)
        self.gateway.generate.return_value = ModelResponse(
            "fake", None, [ToolCall("x", "test", "{}")]
        )
        with self.assertRaises(StepLimitExceeded):
            await self.agent.run("goal")

    def test_bad_graph(self):
        tasks = json.loads(PLAN)
        tasks[0]["after"] = [2]
        with self.assertRaises(ValueError):
            parse_plan(json.dumps(tasks))

    async def test_parallel_and_revision(self):
        started = 0
        both = asyncio.Event()
        replies = iter(
            [
                "bad",
                PLAN,
                "A",
                "B",
                "draft",
                '{"passed":false,"feedback":"edit"}',
                "revision",
                '{"passed":true,"feedback":"ok"}',
            ]
        )

        async def generate(messages, tools):
            nonlocal started
            answer = next(replies)
            if answer in ("A", "B"):
                started += 1
                if started == 2:
                    both.set()
                await asyncio.wait_for(both.wait(), 1)
            return reply(answer)

        self.gateway.generate.side_effect = generate
        run = fresh("goal", "live", "fake")
        await execute(run, gateway=self.gateway)
        self.assertEqual(run["status"], "done")
        self.assertEqual(run["result"], "revision")
        self.assertEqual(run["tokens"], 40)

        calls = self.gateway.generate.await_args_list
        for call, instruction in zip(
            calls[-4:], [prompt.WRITER, prompt.REVIEWER, prompt.REVISION, prompt.REVIEWER]
        ):
            self.assertEqual(call.kwargs["messages"][0]["content"], instruction + "\n" + prompt.COMMON)
        self.assertEqual([n["after"] for n in run["nodes"][-3:]], [[3], [4], [5]])

    async def test_graph_dependencies_and_review_limit(self):
        plan = json.loads(PLAN)
        plan.append(dict(plan[0], title="join", after=[2, 1]))
        plan.append(dict(plan[0], title="end", after=[3]))
        observed = {}

        async def generate(messages, tools):
            data = json.loads(messages[-1]["content"])
            if "task" in data:
                title = data["task"]["title"]
                observed[title] = data["dependencies"]
                return reply("output " + title)
            if "work" in data:
                return reply("draft")
            if "draft" in data:
                return reply('{"passed":false,"feedback":"incomplete"}')
            return reply(json.dumps(plan))

        self.gateway.generate.side_effect = generate
        run = fresh("goal", "live", "fake")
        with patch("agent_core.team.settings", settings.model_copy(update={"MAX_REVISIONS": 0})):
            await execute(run, gateway=self.gateway)
        self.assertEqual(run["status"], "needs_review", run)
        self.assertEqual(run["review"]["feedback"], "incomplete")
        self.assertEqual(observed["join"], ["output 1", "output 0"])
        self.assertEqual(observed["end"], ["output join"])
        self.assertEqual(self.gateway.generate.await_count, 7)


@unittest.skipUnless(
    os.getenv("TEST_DATABASE_URL"), "Set TEST_DATABASE_URL for PostgreSQL tests"
)
class Web(unittest.TestCase):
    def test_demo_and_persistence(self):
        with (
            patch.dict(
                os.environ,
                DATABASE_URL=os.environ["TEST_DATABASE_URL"],
                APP_TOKEN="local-test",
            ),
        ):
            with TestClient(app) as client:
                self.assertEqual(client.get("/health").status_code, 200)
                self.assertEqual(client.get("/api/runs").status_code, 401)
                client.headers["Authorization"] = "Bearer local-test"
                url = "/api/runs"
                item = client.post(
                    url, json={"goal": "test", "key": "secret-demo"}
                ).json()
                path = url + "/" + item["id"]
                self.assertNotIn("secret-demo", client.get(path).text)
                for _ in range(60):
                    if client.get(path).json()["status"] == "done":
                        break
                    time.sleep(0.1)
                self.assertEqual(client.get(path).json()["status"], "done")
                other = client.post(url, json={"goal": "cancel"}).json()
                self.assertEqual(
                    client.post(url + "/" + other["id"] + "/cancel").json()["status"],
                    "cancelled",
                )
            with TestClient(app) as client:
                client.headers["Authorization"] = "Bearer local-test"
                restored = client.get(path).json()
                self.assertTrue(restored["result"])
                self.assertTrue(restored["review"]["passed"])
                self.assertEqual(restored["nodes"][-1]["role"], "Reviewer")
