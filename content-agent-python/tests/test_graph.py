"""End-to-end tests of every branch of the graph, fully offline."""
import json

from app.config import Settings
from app.graph import Deps, build_graph
from app.llm.base import Reply
from app.llm.fake import FakeLLM
from app.memory import Memory
from app.notify import ConsoleNotifier
from app.runner import run_once
from tests.conftest import NOW, art

ARTICLES = [art("How agent memory works: a guide", "https://huggingface.co/blog/memory"),
            art("AI startup raises funding", "https://news.google.com/x")]
GOOD_JUDGE = json.dumps([{"id": 1, "educational": 5, "simplicity": 4, "real_life": 4, "novelty": 5, "trust": 5, "reason": "teachable"},
                         {"id": 2, "educational": 1, "simplicity": 3, "real_life": 1, "novelty": 3, "trust": 2, "reason": "news"}])
REPORT = "TOPIC: Agent memory\nSUMMARY: How agents remember.\nSOURCE_URL: https://huggingface.co/blog/memory\n\nReport body"


def make(tmp_path, judge=GOOD_JUDGE, report=REPORT, articles=ARTICLES, memory=None):
    def gen(system, prompt):
        return judge if "Score EVERY" in prompt else "LINKEDIN POST DRAFT"
    deps = Deps(settings=Settings(db_path=":memory:"), llm=FakeLLM(gen, [Reply(text=report)]),
                memory=memory or Memory(":memory:"), notifier=ConsoleNotifier(str(tmp_path)),
                fetch_feeds=lambda urls: (articles, []), tools=[], now=lambda: NOW)
    return deps


def test_happy_path_drafts_emails_and_saves(tmp_path):
    d = make(tmp_path)
    out = build_graph(d).invoke({})
    assert out["outcome"] == "drafted"
    subject, body = d.notifier.sent[0]
    assert "Agent memory" in subject and "LINKEDIN POST DRAFT" in body
    assert "SOURCE NOT VERIFIED" not in body
    assert d.memory.recent_topics() == ["Agent memory"]


def test_no_articles_when_everything_already_used(tmp_path):
    mem = Memory(":memory:")
    for a in ARTICLES:
        mem.save_topic("old", "", a.link)
    d = make(tmp_path, memory=mem)
    assert build_graph(d).invoke({})["outcome"] == "no_articles"
    assert d.llm.calls == []          # no tokens spent on old news


def test_no_strong_topic(tmp_path):
    weak = json.dumps([{"id": 1, "educational": 2, "simplicity": 2, "real_life": 2, "novelty": 2, "trust": 2}])
    d = make(tmp_path, judge=weak)
    assert build_graph(d).invoke({})["outcome"] == "no_strong_topic"


def test_duplicate_topic_is_skipped_not_saved(tmp_path):
    mem = Memory(":memory:")
    mem.save_topic("Agent memory explained", "", "https://other.com/x")
    d = make(tmp_path, memory=mem)
    assert build_graph(d).invoke({})["outcome"] == "skipped"
    assert len(mem.all_topics()) == 1


def test_judge_garbage_still_produces_flagged_draft(tmp_path):
    d = make(tmp_path, judge="not json")
    assert build_graph(d).invoke({})["outcome"] == "drafted"
    assert "judge failed" in d.notifier.sent[0][1]


def test_crash_sends_failure_alert_and_logs_run(tmp_path):
    d = make(tmp_path)
    d.fetch_feeds = lambda urls: 1 / 0
    result = run_once(d)
    assert result["outcome"] == "error"
    assert d.notifier.sent[0][0] == "Content agent FAILED"
    assert d.memory.recent_runs()[0]["outcome"] == "error"
