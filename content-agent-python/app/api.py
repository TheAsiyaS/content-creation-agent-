"""
api.py - a small FastAPI service around the agent.

  GET  /health                  liveness check (Docker / cloud uses this)
  POST /run                     trigger a run now (runs in the background)
  GET  /runs                    recent runs and their outcomes
  GET  /topics                  everything in memory
  POST /topics/{id}/approve     mark a draft Approved (human-in-the-loop record)
  POST /topics/{id}/reject      mark a draft Rejected

When the API starts it also starts the daily scheduler, so one container
does everything. Start: uvicorn app.api:app --port 8000, then open /docs.
"""
from __future__ import annotations

import logging
from contextlib import asynccontextmanager

from apscheduler.schedulers.background import BackgroundScheduler
from fastapi import BackgroundTasks, FastAPI, HTTPException

from .config import get_settings
from .memory import Memory
from .runner import build_deps, run_once

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
settings = get_settings()
memory = Memory(settings.db_path)


def _run() -> None:
    run_once(build_deps(settings))


@asynccontextmanager
async def lifespan(app: FastAPI):
    sched = BackgroundScheduler(timezone=settings.timezone)
    sched.add_job(_run, "cron", hour=settings.run_hour, minute=0)
    sched.start()
    yield
    sched.shutdown()


app = FastAPI(title="AI Content Agent", version="1.0", lifespan=lifespan)


@app.get("/health")
def health():
    return {"status": "ok", "provider": settings.llm_provider}


@app.post("/run", status_code=202)
def trigger_run(background: BackgroundTasks):
    background.add_task(_run)
    return {"status": "started", "hint": "check GET /runs in a minute"}


@app.get("/runs")
def runs(limit: int = 20):
    return memory.recent_runs(limit)


@app.get("/topics")
def topics():
    return memory.all_topics()


def _set(topic_id: int, status: str):
    if not memory.set_status(topic_id, status):
        raise HTTPException(404, "topic not found")
    return {"id": topic_id, "status": status}


@app.post("/topics/{topic_id}/approve")
def approve(topic_id: int):
    return _set(topic_id, "Approved")


@app.post("/topics/{topic_id}/reject")
def reject(topic_id: int):
    return _set(topic_id, "Rejected")
