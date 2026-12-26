"""Exercise the real SDK against a loopback-only fixture."""

import asyncio
import json
import os
import threading
import time
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from unittest.mock import patch

from fastapi.testclient import TestClient

from agent_core.api import app
from agent_core.providers import make_gateway
from agent_core.settings import settings
from tests.test_runtime import PLAN


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def do_POST(self):
        payload = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        self.server.requests.append((self.path, payload["model"], self.headers["Authorization"]))
        try:
            data = json.loads(payload["messages"][-1]["content"])
        except json.JSONDecodeError:
            data = {}
        if set(data) == {"goal"}:
            result = PLAN
        elif "draft" in data and "feedback" not in data:
            result = '{"passed":true,"feedback":"ok"}'
        else:
            result = "answer"
        data = json.dumps(
            {
                "id": "test",
                "object": "chat.completion",
                "model": "local",
                "created": 1,
                "usage": {
                    "prompt_tokens": 4,
                    "completion_tokens": 1,
                    "total_tokens": 5,
                },
                "choices": [
                    {
                        "index": 0,
                        "finish_reason": "stop",
                        "message": {"role": "assistant", "content": result},
                    }
                ],
            }
        ).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)


class Routing(unittest.IsolatedAsyncioTestCase):
    async def test_credentials_and_models(self):
        with ThreadingHTTPServer(("127.0.0.1", 0), Handler) as server:
            server.requests = []
            threading.Thread(target=server.serve_forever, daemon=True).start()
            try:
                for provider, key, expected in [
                    ("openai", "", "server-key"),
                    ("openai", "run-key", "run-key"),
                    ("local", "run-key", "local"),
                    ("local", "", "local-key"),
                ]:
                    config = settings.model_copy(update={
                        "MODEL_PROVIDER": provider,
                        "OPENAI_BASE_URL": f"http://127.0.0.1:{server.server_port}/v1",
                        "SGLANG_HOST": "127.0.0.1",
                        "SGLANG_PORT": server.server_port,
                    })
                    with (
                        patch("agent_core.providers.settings", config),
                        patch.dict(os.environ, OPENAI_API_KEY="server-key",
                                   SGLANG_API_KEY="local-key" if not key else "",
                                   NO_PROXY="127.0.0.1"),
                    ):
                        gateway = make_gateway(key)
                        try:
                            await gateway.generate([{"role": "user", "content": "test"}])
                        finally:
                            await gateway.close()
                    model = config.LOCAL_MODEL if provider == "local" else config.OPENAI_MODEL
                    self.assertEqual(server.requests.pop(), (
                        "/v1/chat/completions", model, f"Bearer {expected}"
                    ))
            finally:
                await asyncio.to_thread(server.shutdown)


@unittest.skipUnless(
    os.getenv("TEST_DATABASE_URL"), "Set TEST_DATABASE_URL for PostgreSQL tests"
)
class Live(unittest.TestCase):
    def test_local_sdk(self):
        with (
            ThreadingHTTPServer(("127.0.0.1", 0), Handler) as server,
        ):
            server.requests = []
            threading.Thread(target=server.serve_forever, daemon=True).start()
            try:
                url = f"http://127.0.0.1:{server.server_port}/v1"
                with (
                    patch.dict(
                        os.environ,
                        DATABASE_URL=os.environ["TEST_DATABASE_URL"],
                        APP_TOKEN="test",
                        NO_PROXY="127.0.0.1",
                    ),
                    patch("agent_core.providers.settings", settings.model_copy(update={
                        "MODEL_PROVIDER": "openai", "OPENAI_BASE_URL": url,
                    })),
                    TestClient(app) as client,
                ):
                    client.headers["Authorization"] = "Bearer test"
                    reply = client.post(
                        "/api/runs",
                        json={"mode": "live", "goal": "test", "key": "only-fixture"},
                    )
                    self.assertEqual(reply.status_code, 202)
                    for _ in range(100):
                        run = client.get("/api/runs/" + reply.json()["id"]).json()
                        if run["status"] not in ("queued", "running"):
                            break
                        time.sleep(0.05)
                    self.assertEqual(run["result"], "answer", run)
                    self.assertEqual(run["tokens"], 25)
                    self.assertNotIn("only-fixture", json.dumps(run))
            finally:
                server.shutdown()
