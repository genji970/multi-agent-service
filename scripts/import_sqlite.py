"""One-time, read-only import. Stop Orbit before running this module."""

import argparse
import asyncio
import json
import sqlite3
from contextlib import closing
from pathlib import Path

from dotenv import load_dotenv

from agent_core.store import Store


async def migrate(path):
    store = await Store.open()
    try:
        count = 0
        with closing(
            sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True)
        ) as old:
            async with store.db.transaction():
                for key, created, body in old.execute(
                    "SELECT id, created, body FROM runs"
                ):
                    if json.loads(body)["id"] != key:
                        raise ValueError("Invalid source run ID")
                    inserted = await store.db.fetchval(
                        "INSERT INTO orbit_runs VALUES($1,$2,$3::jsonb) ON CONFLICT(id) DO NOTHING RETURNING id",
                        key,
                        created,
                        body,
                    )
                    count += int(inserted is not None)
        return count
    finally:
        await store.close()


if __name__ == "__main__":
    load_dotenv()
    parser = argparse.ArgumentParser()
    parser.add_argument("source", type=Path)
    print("Imported:", asyncio.run(migrate(parser.parse_args().source)))
