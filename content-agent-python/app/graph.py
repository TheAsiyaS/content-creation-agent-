"""
graph.py - the whole workflow as a LangGraph state machine.

This file is the Python version of the n8n canvas. Each n8n node becomes a
function ("node") that reads the shared `state` dict and returns the keys it
wants to update. Each n8n IF node becomes a "router" function that returns
the name of the next node.

    fetch_feeds -> prepare --(no articles)--> notify_no_articles
                      |
                    judge (LLM scores, code picks) --(nothing clears the bar)--> notify_no_strong
                      |
                   research -> check_topic --(dup / no topic)--> notify_skip
                                             |
                                           write -> deliver (email + save memory)

Why LangGraph instead of plain function calls? Branching is explicit and
visible, every step's input/output is inspectable, and it scales to loops,
retries and human-approval pauses when you add them later.
"""
from __future__ import annotations

import json
import logging
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Callable, TypedDict

from langgraph.graph import END, START, StateGraph

from . import prompts
from .agent import run_agent
from .config import Settings
from .dedupe import check_duplicate
from .llm.base import LLM, Tool
from .memory import Memory
from .models import Article
from .notify import Notifier
from .parsing import parse_judge_json, parse_report_header
from .ranking import dedupe, pick_winner, shortlist

log = logging.getLogger(__name__)


class State(TypedDict, total=False):
    raw_articles: list[Article]
    feed_errors: list[str]
    previous_topics: list[str]
    candidates: list          # list[Candidate]
    pick: Any                 # Pick
    report: str
    seen_urls: list[str]
    tool_log: list[dict]
    topic: Any                # TopicDetails
    duplicate: Any            # DuplicateCheck
    draft: str
    outcome: str              # final status of the run
    saved_id: int


@dataclass
class Deps:
    """Everything the nodes need from the outside world. Passing them in
    (instead of importing globals) is dependency injection: tests swap in a
    FakeLLM, an in-memory DB and a fake feed fetcher."""
    settings: Settings
    llm: LLM
    memory: Memory
    notifier: Notifier
    fetch_feeds: Callable[[list[str]], tuple[list[Article], list[str]]]
    tools: list[Tool] = field(default_factory=list)
    now: Callable[[], datetime] = lambda: datetime.now(timezone.utc)


def build_graph(d: Deps):
    s = d.settings

    # ---------------------------------------------------------------- nodes
    def fetch_feeds(state: State) -> State:
        articles, errors = d.fetch_feeds(s.feeds)
        return {"raw_articles": articles, "feed_errors": errors}

    def prepare(state: State) -> State:
        fresh = dedupe(state["raw_articles"], d.memory.used_urls())
        cands = shortlist(fresh, d.now(), s.keep_top, s.half_life_days)
        log.info("%d raw -> %d fresh -> %d candidates", len(state["raw_articles"]), len(fresh), len(cands))
        return {"candidates": cands, "previous_topics": d.memory.recent_topics(60)}

    def judge(state: State) -> State:
        text = "\n\n".join(
            f"[{c.id}] {c.title}\nSource type: {c.source_type} | Published: {c.published}\nURL: {c.link}\n{c.snippet}"
            for c in state["candidates"])
        prompt = prompts.JUDGE_PROMPT.format(previous_topics=json.dumps(state["previous_topics"]), candidates=text)
        try:
            raw = d.llm.generate(prompts.JUDGE_SYSTEM, prompt, temperature=0.2)
            rows = parse_judge_json(raw)
        except Exception as exc:  # noqa: BLE001 - judge failure falls back to pre-score
            log.warning("judge call failed: %s", exc)
            rows = None
        result = pick_winner(state["candidates"], rows, s.judge_share, s.min_final, s.min_educational, s.min_novelty)
        return {"pick": result}

    def research(state: State) -> State:
        w = state["pick"].winner
        task = prompts.RESEARCH_PROMPT.format(
            title=w.title, link=w.link, published=w.published, source_type=w.source_type,
            snippet=w.snippet, reason=w.reason, previous_topics=json.dumps(state["previous_topics"]))
        res = run_agent(d.llm, prompts.RESEARCH_SYSTEM, task, d.tools, s.max_agent_steps)
        return {"report": res.report, "seen_urls": sorted(res.seen_urls), "tool_log": res.tool_log}

    def check_topic(state: State) -> State:
        allowed = {state["pick"].winner.link, *state["seen_urls"]}
        topic = parse_report_header(state["report"], allowed)
        dup = (check_duplicate(topic.topic, topic.source_url, d.memory.all_topics(), s.duplicate_threshold)
               if topic.topic_found else None)
        return {"topic": topic, "duplicate": dup}

    def write(state: State) -> State:
        draft = d.llm.generate(prompts.WRITER_SYSTEM, prompts.WRITER_PROMPT.format(report=state["report"]))
        return {"draft": draft}

    def deliver(state: State) -> State:
        t, dup, p = state["topic"], state["duplicate"], state["pick"]
        w = p.winner
        warn = "" if t.source_verified else "⚠ SOURCE NOT VERIFIED: check the link before posting.\n\n"
        judge_note = "" if p.judge_ok else " [judge failed: picked by code pre-score only]"
        body = (
            f"{warn}TOPIC: {t.topic}\nSOURCE: {t.source_url or 'none'}\n"
            f"Closest past topic: {dup.closest_match or 'none'} (similarity {dup.similarity})\n\n"
            f"Why this article: score {w.final_score} ({w.source_type} source){judge_note}\n"
            f"Judge's reason: {w.reason}\nScores: {json.dumps(w.scores)}\n"
            f"Runners-up:\n" + "\n".join(p.runners_up) + "\n\n"
            f"Tools used: {', '.join(x['tool'] for x in state.get('tool_log', [])) or 'none'}\n"
            + _feed_note(state) + "\n==============================\n\n" + state["draft"]
        )
        # Send first, then save: if email fails, the topic is not burned and can be retried.
        d.notifier.send(f"Today's Agentic AI topic: {t.topic}", body)
        saved_id = d.memory.save_topic(t.topic, t.summary, t.source_url)
        return {"outcome": "drafted", "saved_id": saved_id}

    def notify_no_articles(state: State) -> State:
        d.notifier.send("Content agent: no new articles today",
                        "All articles in today's feeds were already used, or every feed failed.\n" + _feed_note(state))
        return {"outcome": "no_articles"}

    def notify_no_strong(state: State) -> State:
        d.notifier.send("Content agent: no strong teaching topic today",
                        "No article cleared the teaching-value bar today, so nothing was researched or saved.\n\n"
                        f"Best rejected: {state['pick'].best_rejected or 'none'}\n\n"
                        "If this happens often, lower MIN_FINAL in .env or add better feeds.")
        return {"outcome": "no_strong_topic"}

    def notify_skip(state: State) -> State:
        t, dup = state["topic"], state["duplicate"]
        if not t.topic_found:
            msg = "The agent found no teachable topic in today's winning article."
        else:
            msg = (f"Skipped duplicate topic: {t.topic}\nClosest past topic: {dup.closest_match} "
                   f"({dup.reason}, similarity {dup.similarity})")
        d.notifier.send("Content agent: no fresh topic today", msg + "\n\nNo content was generated and nothing was saved.")
        return {"outcome": "skipped"}

    # -------------------------------------------------------------- routers
    def has_articles(state: State) -> str:
        return "judge" if state["candidates"] else "notify_no_articles"

    def strong_candidate(state: State) -> str:
        return "research" if state["pick"].strong_candidate else "notify_no_strong"

    def fresh_topic(state: State) -> str:
        t, dup = state["topic"], state["duplicate"]
        return "write" if t.topic_found and not dup.is_duplicate else "notify_skip"

    # ---------------------------------------------------------------- wiring
    g = StateGraph(State)
    for name, fn in [("fetch_feeds", fetch_feeds), ("prepare", prepare), ("judge", judge),
                     ("research", research), ("check_topic", check_topic), ("write", write),
                     ("deliver", deliver), ("notify_no_articles", notify_no_articles),
                     ("notify_no_strong", notify_no_strong), ("notify_skip", notify_skip)]:
        g.add_node(name, fn)

    g.add_edge(START, "fetch_feeds")
    g.add_edge("fetch_feeds", "prepare")
    g.add_conditional_edges("prepare", has_articles, ["judge", "notify_no_articles"])
    g.add_conditional_edges("judge", strong_candidate, ["research", "notify_no_strong"])
    g.add_edge("research", "check_topic")
    g.add_conditional_edges("check_topic", fresh_topic, ["write", "notify_skip"])
    g.add_edge("write", "deliver")
    for terminal in ("deliver", "notify_no_articles", "notify_no_strong", "notify_skip"):
        g.add_edge(terminal, END)
    return g.compile()


def _feed_note(state: State) -> str:
    errs = state.get("feed_errors") or []
    return ("Feeds that failed today:\n- " + "\n- ".join(errs) + "\n") if errs else ""
