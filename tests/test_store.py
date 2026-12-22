import json
import os
import sqlite3
import tempfile
import unittest
from contextlib import closing
from pathlib import Path
from unittest.mock import patch

from agent_core.store import Store
from agent_core.team import fresh
from scripts.import_sqlite import migrate


@unittest.skipUnless(
    os.getenv("TEST_DATABASE_URL"), "Set TEST_DATABASE_URL for PostgreSQL tests"
)
class Postgres(unittest.IsolatedAsyncioTestCase):
    async def test_import_and_recovery(self):
        run = fresh("Summarize the café review", "demo", "demo")
        run["nodes"].append({"status": "running"})
        with (
            tempfile.TemporaryDirectory() as directory,
            patch.dict(os.environ, DATABASE_URL=os.environ["TEST_DATABASE_URL"]),
        ):
            path = Path(directory) / "runs.db"
            with closing(sqlite3.connect(path)) as db:
                db.execute("CREATE TABLE runs(id TEXT,created REAL,body TEXT)")
                db.execute(
                    "INSERT INTO runs VALUES(?,?,?)",
                    (run["id"], run["created"], json.dumps(run)),
                )
                db.commit()
            self.assertEqual(await migrate(path), 1)
            self.assertEqual(await migrate(path), 0)
            store = await Store.open()
            try:
                with self.assertRaises(RuntimeError):
                    await Store.open()
                record = await store.get(run["id"])
                self.assertEqual(record["status"], "interrupted")
                self.assertEqual(record["nodes"][0]["status"], "interrupted")
                self.assertEqual(record["goal"], "Summarize the café review")
                self.assertEqual((await store.recent())[0]["id"], run["id"])
            finally:
                await store.close()
