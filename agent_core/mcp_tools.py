"""Read-only MCP services for Orbit workers, using the SDK's in-memory transport."""

import asyncio
import json
import os
import re
import stat
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Annotated

import asyncpg
import httpx
from mcp.server.fastmcp import FastMCP
from mcp.shared.memory import create_connected_server_and_client_session
from pydantic import Field

from .settings import settings
from .tools import ToolDefinition, ToolExecutor, create_default_registry

MAX_TEXT = 12000
Limit = Annotated[int, Field(ge=1, le=50)]


def parts(path):
    if not path:
        return []
    items = path.split("/")
    if any(
        not item or item.startswith(".") or "\\" in item or "\x00" in item
        for item in items
    ):
        raise ValueError("Invalid path")
    return items


def filesystem(server, root):
    def access(path, listing):
        # Walk relative to directory descriptors so a replaced symlink cannot escape.
        flags = os.O_RDONLY | os.O_NOFOLLOW
        items = parts(path)
        fd = os.open(root, flags | os.O_DIRECTORY)
        try:
            for i, item in enumerate(items):
                directory = listing or i < len(items) - 1
                child = os.open(
                    item,
                    flags | (os.O_DIRECTORY if directory else os.O_NONBLOCK),
                    dir_fd=fd,
                )
                os.close(fd)
                fd = child
            if listing:
                with os.scandir(fd) as entries:
                    names = []
                    for entry in entries:
                        if not entry.name.startswith(".") and not entry.is_symlink():
                            names.append(
                                entry.name
                                + ("/" if entry.is_dir(follow_symlinks=False) else "")
                            )
                        if len(names) >= 100:
                            break
                return json.dumps(sorted(names), ensure_ascii=False)
            if not stat.S_ISREG(os.fstat(fd).st_mode):
                raise ValueError("Expected a text file")
            with open(fd, encoding="utf-8", closefd=False) as stream:
                return stream.read(MAX_TEXT + 1)
        finally:
            os.close(fd)

    @server.tool()
    async def filesystem_list(path: str = "") -> str:
        """List up to 100 names in a relative folder of the shared workspace."""
        return await asyncio.to_thread(access, path, True)

    @server.tool()
    async def filesystem_read(path: str) -> str:
        """Read a UTF-8 text file under the shared workspace by relative path."""
        return await asyncio.to_thread(access, path, False)


def github(server, repo):
    headers = {"Accept": "application/vnd.github+json"}
    if token := os.getenv("MCP_GITHUB_TOKEN"):
        headers["Authorization"] = f"Bearer {token}"

    async def fetch(endpoint, **params):
        async with httpx.AsyncClient(timeout=12, headers=headers) as client:
            response = await client.get(
                f"https://api.github.com/repos/{repo}/{endpoint}", params=params
            )
            response.raise_for_status()
            return response.json()

    @server.tool(
        description=f"List a directory or read a UTF-8 source file in {repo} on its default branch."
    )
    async def github_contents(path: str = "") -> str:
        from base64 import b64decode
        from urllib.parse import quote

        data = await fetch(
            "contents/" + "/".join(quote(x, safe="") for x in parts(path))
        )
        if isinstance(data, list):
            return json.dumps([item["path"] for item in data[:100]], ensure_ascii=False)
        if data.get("encoding") != "base64":
            raise ValueError("Unsupported GitHub content")
        return b64decode(data["content"]).decode("utf-8")

    @server.tool(description=f"List recent open issues and pull requests in {repo}.")
    async def github_issues(limit: Limit = 10) -> str:
        items = await fetch("issues", per_page=limit, state="open")
        return json.dumps(
            [
                {
                    "number": i["number"],
                    "title": i["title"],
                    "url": i["html_url"],
                    "kind": "PR" if "pull_request" in i else "issue",
                }
                for i in items
            ],
            ensure_ascii=False,
        )


def postgres(server, config):
    async def read(url, query, *args):
        db = await asyncpg.connect(url, timeout=5, command_timeout=8)
        try:
            async with db.transaction(readonly=True):
                rows = await db.fetch(query, *args)
                return json.dumps(
                    [dict(r) for r in rows], default=str, ensure_ascii=False
                )
        finally:
            await db.close()

    if app_url := os.getenv("DATABASE_URL"):

        @server.tool()
        async def postgres_run_stats() -> str:
            """Count Orbit runs by status, without accessing goals or answers."""
            return await read(
                app_url,
                """
                SELECT body->>'status' AS status, count(*) AS runs
                FROM public.orbit_runs GROUP BY 1 ORDER BY 1
            """,
            )

    tables = [t.strip() for t in config.MCP_POSTGRES_TABLES.split(",") if t.strip()]
    url = os.getenv("MCP_DATABASE_URL")
    if not tables or not url:
        return
    if not all(
        re.fullmatch(r"[a-z_][a-z0-9_]{0,62}\.[a-z_][a-z0-9_]{0,62}", t) for t in tables
    ):
        raise ValueError("Use schema.table in MCP_POSTGRES_TABLES")

    @server.tool(
        description=f"Read sample rows from an allowed PostgreSQL table or view. Choose from {tables}."
    )
    async def postgres_rows(table: str, limit: Limit = 10) -> str:
        if table not in tables:
            raise ValueError("Table is not allowed")
        schema, name = table.split(".")
        return await read(
            url,
            f"""SELECT left(row_to_json(t)::text, 2000) AS row
            FROM "{schema}"."{name}" AS t LIMIT $1""",
            limit,
        )


def bind(session, name):
    async def invoke(**kwargs):
        result = await session.call_tool(name, arguments=kwargs)
        if result.isError:
            raise ValueError("MCP request failed. Check access and arguments.")
        text = "\n".join(item.text for item in result.content if item.type == "text")
        return text[:MAX_TEXT] + ("… [truncated]" if len(text) > MAX_TEXT else "")

    return invoke


@asynccontextmanager
async def worker_tools(config=settings):
    server = FastMCP("Orbit", log_level="WARNING")
    if config.MCP_GITHUB_REPO:
        github(server, config.MCP_GITHUB_REPO)
    if config.MCP_FILESYSTEM_ROOT:
        root = Path(__file__).resolve().parents[1] / config.MCP_FILESYSTEM_ROOT
        filesystem(server, root)
    if config.MCP_POSTGRES_ENABLED:
        postgres(server, config)
    registry = create_default_registry()
    async with create_connected_server_and_client_session(server) as session:
        for tool in (await session.list_tools()).tools:
            registry.register(
                ToolDefinition(
                    tool.name,
                    tool.description or "",
                    tool.inputSchema,
                    bind(session, tool.name),
                )
            )
        yield ToolExecutor(registry)
