import json
import os
import tempfile
import unittest
from pathlib import Path
from uuid import uuid4
from unittest.mock import AsyncMock, patch

import asyncpg
import httpx

from agent_core.gateway import ModelResponse, ToolCall
from agent_core.mcp_tools import worker_tools
from agent_core.settings import settings
from agent_core.team import execute, fresh
from tests.test_runtime import PLAN, reply


async def call(tools, name, **args):
    return await tools.execute(ToolCall("test", name, json.dumps(args)))


class MCP(unittest.IsolatedAsyncioTestCase):
    async def test_files_and_worker_scope(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "note.txt").write_text("sample")
            (root / "link").symlink_to(root / "note.txt")
            config = settings.model_copy(update={"MCP_FILESYSTEM_ROOT": directory})
            async with worker_tools(config) as tools:
                listing = await call(tools, "filesystem_list")
                self.assertEqual(json.loads(listing.result), ["note.txt"])
                for path in ["../note.txt", "/etc/passwd", ".env", "link"]:
                    result = await call(tools, "filesystem_read", path=path)
                    self.assertFalse(result.success)
                    self.assertNotIn(directory, result.error)

            schemas = []

            async def generate(messages, tools):
                payload = json.loads(messages[1]["content"])
                schemas.append(("task" in payload, bool(tools)))
                if "task" in payload:
                    if messages[-1]["role"] == "tool":
                        return reply(json.loads(messages[-1]["content"])["result"])
                    return ModelResponse(
                        "mock",
                        None,
                        [ToolCall("read", "filesystem_read", '{"path":"note.txt"}')],
                    )
                if "work" in payload:
                    return reply(payload["work"]["1"][1])
                if "draft" in payload:
                    return reply('{"passed":true,"feedback":"ok"}')
                return reply(PLAN)

            gateway = AsyncMock()
            gateway.generate.side_effect = generate
            run = fresh("read note", "live", "mock")
            with patch("agent_core.team.worker_tools", lambda: worker_tools(config)):
                await execute(run, gateway=gateway)
            self.assertEqual(run["result"], "sample", run)
            self.assertTrue(all(worker == enabled for worker, enabled in schemas))
            self.assertEqual(
                run["nodes"][1]["tools"], [{"name": "filesystem_read", "success": True}]
            )

    async def test_github(self):
        client = AsyncMock()
        client.__aenter__.return_value = client
        client.get.return_value = httpx.Response(
            200,
            json={"encoding": "base64", "content": "YWJj"},
            request=httpx.Request("GET", "https://api.github.com"),
        )
        config = settings.model_copy(update={"MCP_GITHUB_REPO": "org/project"})
        with patch("agent_core.mcp_tools.httpx.AsyncClient", return_value=client):
            async with worker_tools(config) as tools:
                result = await call(tools, "github_contents", path="docs/test.md")
                self.assertEqual(result.result, "abc")
                self.assertFalse(
                    (await call(tools, "github_contents", path="../other")).success
                )
                client.get.assert_awaited_once_with(
                    "https://api.github.com/repos/org/project/contents/docs/test.md",
                    params={},
                )

    @unittest.skipUnless(os.getenv("TEST_DATABASE_URL"), "Requires test PostgreSQL")
    async def test_read_only_postgres(self):
        url = os.environ["TEST_DATABASE_URL"]
        table = "public.mcp_fixture_" + uuid4().hex
        config = settings.model_copy(
            update={
                "MCP_POSTGRES_ENABLED": True,
                "MCP_POSTGRES_TABLES": table,
            }
        )
        db = await asyncpg.connect(url)
        try:
            await db.execute(f"""CREATE VIEW {table} AS
                SELECT current_setting('transaction_read_only') AS readonly""")
            with patch.dict(os.environ, MCP_DATABASE_URL=url, DATABASE_URL=url):
                from agent_core.store import Store

                store = await Store.open()
                await store.close()
                async with worker_tools(config) as tools:
                    self.assertTrue((await call(tools, "postgres_run_stats")).success)
                    result = await call(tools, "postgres_rows", table=table)
                    self.assertEqual(
                        json.loads(json.loads(result.result)[0]["row"])["readonly"],
                        "on",
                    )
                    for denied in ["public.orbit_runs", table + "; SELECT 1"]:
                        self.assertFalse(
                            (await call(tools, "postgres_rows", table=denied)).success
                        )
        finally:
            await db.execute(f"DROP VIEW IF EXISTS {table}")
            await db.close()
