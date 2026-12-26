import asyncio
import os
import secrets
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Literal

from dotenv import load_dotenv
from fastapi import Depends, FastAPI, HTTPException, Request
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field, SecretStr

from .store import Store
from .providers import make_gateway
from .settings import settings
from .team import execute, fresh

load_dotenv()
ROOT = Path(__file__).resolve().parents[1]


@asynccontextmanager
async def lifespan(app):
    app.state.store = await Store.open()
    app.state.jobs = {}
    try:
        yield
    finally:
        jobs = list(app.state.jobs.values())
        for job in jobs:
            job.cancel()
        await asyncio.gather(*jobs, return_exceptions=True)
        await app.state.store.close()


app = FastAPI(lifespan=lifespan, docs_url=None, redoc_url=None, openapi_url=None)


async def auth(request: Request):
    token = os.getenv("APP_TOKEN")
    if not token:
        raise HTTPException(503, "Set APP_TOKEN on the server.")
    if not secrets.compare_digest(
        request.headers.get("authorization", "").encode(), f"Bearer {token}".encode()
    ):
        raise HTTPException(401, "Check your access token.")
    return request.app.state


AUTH = Depends(auth)


class Start(BaseModel):
    goal: str = Field(min_length=1, max_length=6000)
    mode: Literal["demo", "live"] = "demo"
    model: str = Field(default="", max_length=128)
    key: SecretStr | None = None


@app.get("/health")
async def health():
    await app.state.store.ping()
    return {"ok": True}


@app.get("/api/runs")
async def recent(state=AUTH):
    return {
        "runs": await state.store.recent(),
        "model": settings.model,
        "endpoint": settings.endpoint,
        "provider": settings.MODEL_PROVIDER,
    }


@app.get("/api/runs/{key}")
async def detail(key: str, state=AUTH):
    run = await state.store.get(key)
    if not run:
        raise HTTPException(404, "Run not found.")
    return run


@app.post("/api/runs", status_code=202)
async def start(body: Start, state=AUTH):
    if len(state.jobs) >= settings.MAX_ACTIVE_RUNS:
        raise HTTPException(
            429, "Run limit reached. Wait for one to finish."
        )
    if not body.goal.strip() or "\x00" in body.goal + body.model:
        raise HTTPException(400, "Enter a goal.")
    model = settings.model
    if body.mode == "live" and body.model.strip() not in ("", model):
        raise HTTPException(400, "Model selection is controlled by config.sh.")
    gateway = None
    if body.mode == "live":
        try:
            gateway = make_gateway(
                body.key.get_secret_value() if body.key else ""
            )
        except Exception:  # noqa: BLE001 - hide provider details at the API boundary
            raise HTTPException(400, "Check the model and API key settings.") from None
    run = fresh(body.goal.strip(), body.mode, model if gateway else "demo")
    await state.store.save(run)

    async def work():
        try:
            await execute(run, state.store.save, gateway)
        finally:
            if gateway:
                await gateway.close()

    job = asyncio.create_task(work())
    state.jobs[run["id"]] = job
    job.add_done_callback(lambda _: state.jobs.pop(run["id"], None))
    return run


@app.post("/api/runs/{key}/cancel")
async def cancel(key: str, state=AUTH):
    job = state.jobs.get(key)
    if job:
        job.cancel()
        await asyncio.gather(job, return_exceptions=True)
    run = await detail(key, state)
    if run["status"] == "queued":
        run["status"] = "cancelled"
        await state.store.save(run)
    return run


app.mount(
    "/", StaticFiles(directory=ROOT / "frontend/dist", html=True, check_dir=False)
)
