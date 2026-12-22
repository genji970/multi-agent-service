"""PostgreSQL storage for the single-process Orbit server."""

import asyncio
import json
import os

import asyncpg


class Store:
    def __init__(self, db):
        self.db = db
        self.lock = asyncio.Lock()

    @classmethod
    async def open(cls):
        url = os.getenv("DATABASE_URL")
        if not url:
            raise RuntimeError("DATABASE_URL is required. See README.md.")
        db = await asyncpg.connect(url, timeout=10, command_timeout=15)
        try:
            # Recovery may only run when no other scheduler owns this database.
            if not await db.fetchval("SELECT pg_try_advisory_lock(642135790)"):
                raise RuntimeError("Another Orbit instance owns this database.")
            async with db.transaction():
                await db.execute("""
                    CREATE TABLE IF NOT EXISTS orbit_runs (
                        id TEXT PRIMARY KEY,
                        created DOUBLE PRECISION NOT NULL,
                        body JSONB NOT NULL
                    );
                    CREATE INDEX IF NOT EXISTS orbit_runs_recent ON orbit_runs(created DESC);
                """)
                store = cls(db)
                rows = await db.fetch(
                    "SELECT body FROM orbit_runs WHERE body->>'status' IN ('queued','running')"
                )
                for row in rows:
                    run = json.loads(row["body"])
                    run.update(
                        status="interrupted",
                        error="The server stopped. Start a new run.",
                    )
                    for node in run["nodes"]:
                        if node["status"] in ("queued", "running"):
                            node["status"] = "interrupted"
                    await store.save(run)
                return store
        except BaseException:
            await db.close()
            raise

    async def close(self):
        await self.db.close()

    async def save(self, run):
        async with self.lock:
            await self.db.execute(
                """
                INSERT INTO orbit_runs(id,created,body) VALUES($1,$2,$3::jsonb)
                ON CONFLICT(id) DO UPDATE SET body=excluded.body
            """,
                run["id"],
                run["created"],
                json.dumps(run, ensure_ascii=False),
            )

    async def get(self, key):
        async with self.lock:
            data = await self.db.fetchval(
                "SELECT body FROM orbit_runs WHERE id=$1", key
            )
        return json.loads(data) if data else None

    async def recent(self):
        async with self.lock:
            rows = await self.db.fetch("""
                SELECT id,body->>'goal' AS goal,body->>'status' AS status
                FROM orbit_runs ORDER BY created DESC LIMIT 50
            """)
        return [dict(row) for row in rows]

    async def ping(self):
        async with self.lock:
            await self.db.execute("SELECT 1")
