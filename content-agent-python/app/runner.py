"""
runner.py - run the graph once, with error alerting and a run log.

Replaces the n8n "Content_Agent_Errors" workflow: if anything raises, you get
a "Content agent FAILED" email with the step and the error, and the run is
recorded as 'error' in the runs table.
"""
from __future__ import annotations

import logging
import traceback

from .config import Settings, get_settings
from .feeds import fetch_all
from .graph import Deps, build_graph
from .llm import get_llm
from .memory import Memory
from .notify import get_notifier
from .tools import DEFAULT_TOOLS

log = logging.getLogger(__name__)


def build_deps(settings: Settings | None = None, dry_run: bool = False) -> Deps:
    settings = settings or get_settings()
    return Deps(
        settings=settings,
        llm=get_llm(settings),
        memory=Memory(settings.db_path),
        notifier=get_notifier(settings, dry_run=dry_run),
        fetch_feeds=fetch_all,
        tools=DEFAULT_TOOLS,
    )


def run_once(deps: Deps) -> dict:
    run_id = deps.memory.start_run()
    try:
        final = build_graph(deps).invoke({})
        outcome = final.get("outcome", "unknown")
        topic = final.get("topic")
        deps.memory.finish_run(run_id, outcome, topic.topic if topic and topic.topic_found else "")
        log.info("run %s finished: %s", run_id, outcome)
        return {"run_id": run_id, "outcome": outcome, "topic": topic.topic if topic else None,
                "saved_id": final.get("saved_id")}
    except Exception as exc:  # noqa: BLE001 - top-level safety net
        tb = traceback.format_exc()
        log.error("run %s failed: %s", run_id, exc)
        deps.memory.finish_run(run_id, "error", f"{type(exc).__name__}: {exc}")
        try:
            deps.notifier.send("Content agent FAILED",
                               f"Run: {run_id}\nError: {type(exc).__name__}: {exc}\n\n{tb[-3000:]}")
        except Exception:  # noqa: BLE001 - if email itself is broken, the log still has it
            log.exception("could not send failure alert")
        return {"run_id": run_id, "outcome": "error", "error": str(exc)}
