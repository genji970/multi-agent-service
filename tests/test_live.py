"""Exercise the real SDK against a loopback-only fixture."""

import json
import os
import threading
import time
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from unittest.mock import patch

from fastapi.testclient import TestClient

from agent_core.api import app
from tests.test_runtime import PLAN


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def do_POST(self):
        payload = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        system = payload["messages"][0]["content"]
        if "JSON array" in system:
            result = PLAN
        elif "passed" in system:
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


@unittest.skipUnless(
    os.getenv("TEST_DATABASE_URL"), "Set TEST_DATABASE_URL for PostgreSQL tests"
)
class Live(unittest.TestCase):
    def test_local_sdk(self):
        with (
            ThreadingHTTPServer(("127.0.0.1", 0), Handler) as server,
        ):
            threading.Thread(target=server.serve_forever, daemon=True).start()
            try:
                url = f"http://127.0.0.1:{server.server_port}/v1"
                with (
                    patch.dict(
                        os.environ,
                        DATABASE_URL=os.environ["TEST_DATABASE_URL"],
                        APP_TOKEN="test",
                        OPENAI_BASE_URL=url,
                        NO_PROXY="127.0.0.1",
                    ),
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
