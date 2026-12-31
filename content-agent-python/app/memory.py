"""
memory.py - the agent's long-term memory, in SQLite.

Replaces the n8n Data Table "content_memory" (same columns). SQLite is a single
file, needs no server, and ships with Python. In Docker we mount data/ as a
volume so memory survives container restarts.

Two tables:
  content_memory - every topic we drafted (used for dedupe + novelty)
  runs           - one row per run with its outcome (cheap observability)
"""
from __future__ import annotations

import sqlite3
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path

SCHEMA = """
CREATE TABLE IF NOT EXISTS content_memory (
    id             INTEGER PRIMARY KEY AUTOINCREMENT,
    topic          TEXT NOT NULL,
    summary        TEXT,
    source_url     TEXT,
    generated_date TEXT NOT NULL,
    status         TEXT NOT NULL DEFAULT 'Drafted'   -- Drafted | Approved | Rejected
);
CREATE TABLE IF NOT EXISTS runs (
    id           INTEGER PRIMARY KEY AUTOINCREMENT,
    started_at   TEXT NOT NULL,
    finished_at  TEXT,
    outcome      TEXT,      -- drafted | no_articles | no_strong_topic | skipped | error
    detail       TEXT
);
"""


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


class Memory:
    def __init__(self, db_path: str):
        self.db_path = db_path
        if db_path != ":memory:":
            Path(db_path).parent.mkdir(parents=True, exist_ok=True)
        self._shared = sqlite3.connect(db_path, check_same_thread=False) if db_path == ":memory:" else None
        with self._conn() as c:
            c.executescript(SCHEMA)

    @contextmanager
    def _conn(self):
        # ":memory:" must reuse one connection (used in tests); files open per call.
        conn = self._shared or sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        try:
            yield conn
            conn.commit()
        finally:
            if self._shared is None:
                conn.close()

    # ---- content memory ----
    def all_topics(self) -> list[dict]:
        with self._conn() as c:
            rows = c.execute("SELECT * FROM content_memory ORDER BY id").fetchall()
        return [dict(r) for r in rows]

    def used_urls(self) -> set[str]:
        return {r["source_url"] for r in self.all_topics() if r["source_url"]}

    def recent_topics(self, n: int = 60) -> list[str]:
        return [r["topic"] for r in self.all_topics()][-n:]

    def save_topic(self, topic: str, summary: str, source_url: str) -> int:
        with self._conn() as c:
            cur = c.execute(
                "INSERT INTO content_memory (topic, summary, source_url, generated_date, status) "
                "VALUES (?, ?, ?, ?, 'Drafted')",
                (topic, summary, source_url, _now()),
            )
            return cur.lastrowid

    def set_status(self, topic_id: int, status: str) -> bool:
        with self._conn() as c:
            cur = c.execute("UPDATE content_memory SET status = ? WHERE id = ?", (status, topic_id))
            return cur.rowcount > 0

    # ---- run log ----
    def start_run(self) -> int:
        with self._conn() as c:
            return c.execute("INSERT INTO runs (started_at) VALUES (?)", (_now(),)).lastrowid

    def finish_run(self, run_id: int, outcome: str, detail: str = "") -> None:
        with self._conn() as c:
            c.execute("UPDATE runs SET finished_at = ?, outcome = ?, detail = ? WHERE id = ?",
                      (_now(), outcome, detail[:500], run_id))

    def recent_runs(self, n: int = 20) -> list[dict]:
        with self._conn() as c:
            rows = c.execute("SELECT * FROM runs ORDER BY id DESC LIMIT ?", (n,)).fetchall()
        return [dict(r) for r in rows]

