"""
ranking.py - pure functions for dedupe, pre-scoring and winner selection.

"Pure" means no network, no database, no LLM: input in, output out. That is
why this file is easy to unit test, and why it is the first place an
interviewer will look to see if you understand your own system.

Pipeline:
  raw feed items
    -> dedupe (against memory AND within today's batch)
    -> pre_score (cheap heuristic: source trust + recency + keywords)
    -> keep top 12          <- only these go to the paid LLM judge
    -> combine with judge scores -> apply thresholds -> winner or None
"""
from __future__ import annotations

import math
import re
from datetime import datetime, timezone

from .models import SCORE_FIELDS, Article, Candidate, JudgeScore, Pick, RankedCandidate

# ---- Tune these (copied from the n8n "Prepare Research Input" node) ----
SOURCE_WEIGHTS = {"official": 1.0, "engineering": 0.95, "research": 0.9, "news": 0.6, "other": 0.5}
SOURCE_BY_DOMAIN = [
    (re.compile(r"openai\.com|anthropic\.com|deepmind\.google|blog\.google|ai\.meta\.com"), "official"),
    (re.compile(r"huggingface\.co|langchain\.(com|dev)|llamaindex\.ai|microsoft\.com|aws\.amazon\.com"), "engineering"),
    (re.compile(r"arxiv\.org"), "research"),
    (re.compile(r"news\.google\.com"), "news"),
]
TEACH_WORDS = re.compile(
    r"\b(how|why|explained|explainer|guide|tutorial|pattern|patterns|framework|architecture|"
    r"introduc\w*|lessons?|best practices?|step[- ]by[- ]step|build(ing)?|benchmark|evaluat\w*)\b",
    re.I,
)
NEWS_WORDS = re.compile(
    r"\b(raises?|funding|valuation|acquires?|acquisition|stock|shares|ipo|lawsuit|sues|"
    r"layoffs?|ceo|earnings|partnership|deal)\b",
    re.I,
)
# Weights for the judge's 5 rubric scores (from the "Pick Best Article" node).
JUDGE_WEIGHTS = {"educational": 0.30, "simplicity": 0.20, "real_life": 0.20, "novelty": 0.20, "trust": 0.10}


# ---------------------------------------------------------------- normalise
def norm_url(url: str) -> str:
    """Lowercase, drop ?query/#fragment and trailing slashes, so the same page
    shared with tracking params still counts as the same URL."""
    url = (url or "").lower().strip()
    url = re.sub(r"[?#].*$", "", url)
    return url.rstrip("/")


def norm_title(title: str) -> str:
    """Lowercase, drop a trailing ' - Publisher' (Google News adds this), keep
    only letters/digits, collapse spaces."""
    t = (title or "").lower()
    t = re.sub(r"\s+-\s+[^-]+$", "", t)
    t = re.sub(r"[^a-z0-9 ]", " ", t)
    return re.sub(r"\s+", " ", t).strip()


def source_type(link: str) -> str:
    for pattern, kind in SOURCE_BY_DOMAIN:
        if pattern.search(link or ""):
            return kind
    return "other"


# ------------------------------------------------------------------- dedupe
def dedupe(articles: list[Article], used_urls: set[str]) -> list[Article]:
    """Remove articles we already wrote about (URL in memory) and duplicates
    inside today's batch (same URL or same normalised title).

    This runs BEFORE the LLM, so we never pay tokens to judge old news."""
    used = {norm_url(u) for u in used_urls if u}
    seen_urls: set[str] = set()
    seen_titles: set[str] = set()
    fresh = []
    for a in articles:
        if not a.title or not a.link:
            continue
        u, t = norm_url(a.link), norm_title(a.title)
        if u in used or u in seen_urls or t in seen_titles:
            continue
        seen_urls.add(u)
        seen_titles.add(t)
        fresh.append(a)
    return fresh


# ---------------------------------------------------------------- pre-score
def _age_days(published: str, now: datetime) -> float:
    if not published:
        return 0.0
    try:
        dt = datetime.fromisoformat(published.replace("Z", "+00:00"))
    except ValueError:
        return 0.0
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return max(0.0, (now - dt).total_seconds() / 86400)


def pre_score(article: Article, now: datetime, half_life_days: float = 3.0) -> float:
    """Cheap 0..1 score. 40% source trust, 35% recency, 25% keywords.

    recency = 0.5 ** (age / half_life): 1.0 today, 0.5 after 3 days, 0.25 after 6.
    keyword: +0.5 for teaching words, -0.5 for business-news words, shifted to 0..1.
    """
    text = f"{article.title} {article.snippet}"
    recency = math.pow(0.5, _age_days(article.published, now) / half_life_days)
    keyword = (0.5 if TEACH_WORDS.search(text) else 0) - (0.5 if NEWS_WORDS.search(text) else 0)
    score = 0.4 * SOURCE_WEIGHTS.get(article.source_type, 0.5) + 0.35 * recency + 0.25 * (keyword + 0.5)
    return round(score, 3)


def shortlist(articles: list[Article], now: datetime, keep_top: int = 12,
              half_life_days: float = 3.0) -> list[Candidate]:
    """Pre-score every article, keep the top N, and give them ids 1..N
    (the judge refers to articles by these ids)."""
    scored = sorted(
        ((pre_score(a, now, half_life_days), a) for a in articles),
        key=lambda pair: pair[0],
        reverse=True,
    )[:keep_top]
    return [Candidate(id=i + 1, pre_score=s, **a.model_dump()) for i, (s, a) in enumerate(scored)]


# ------------------------------------------------------------- pick winner
def pick_winner(
    candidates: list[Candidate],
    judge_rows: list[JudgeScore] | None,
    judge_share: float = 0.8,
    min_final: float = 0.60,
    min_educational: int = 3,
    min_novelty: int = 3,
) -> Pick:
    """Combine judge scores with the pre-score, then let CODE decide.

    Design choice to defend in interviews: the LLM only *scores*; it does not
    pick. Weights and thresholds live in code, so behaviour is predictable,
    tunable and testable.

    judge_rows=None means the judge call failed or returned garbage. Then we
    fall back to the best pre-scored article (flagged), instead of crashing.
    """
    judge_ok = judge_rows is not None
    by_id = {row.id: row for row in (judge_rows or [])}
    max_pre = max([c.pre_score for c in candidates] + [0.001])

    ranked: list[RankedCandidate] = []
    for c in candidates:
        pre_part = (1 - judge_share) * c.pre_score / max_pre
        row = by_id.get(c.id)
        if row is None:
            ranked.append(RankedCandidate(**c.model_dump(), reason="not scored by the judge",
                                          final_score=round(pre_part, 3)))
            continue
        scores = {k: getattr(row, k) for k in SCORE_FIELDS}
        # Map each 1..5 score to 0..1, then take the weighted sum.
        judge = sum(JUDGE_WEIGHTS[k] * (scores[k] - 1) / 4 for k in SCORE_FIELDS)
        ranked.append(RankedCandidate(**c.model_dump(), judged=True, scores=scores, reason=row.reason,
                                      final_score=round(judge_share * judge + pre_part, 3)))
    ranked.sort(key=lambda r: r.final_score, reverse=True)

    def passes(r: RankedCandidate) -> bool:
        if not judge_ok:
            return True  # judge failed: still send the best pre-scored article, flagged
        return (r.judged and r.final_score >= min_final
                and r.scores["educational"] >= min_educational
                and r.scores["novelty"] >= min_novelty)

    winner = next((r for r in ranked if passes(r)), None)
    best_rejected = None
    if winner is None and ranked:
        top = ranked[0]
        best_rejected = f"{top.final_score} · {top.title} ({top.reason})"
    return Pick(
        strong_candidate=winner is not None,
        judge_ok=judge_ok,
        winner=winner,
        runners_up=[f"{r.final_score} · {r.title}" for r in ranked if r is not winner][:3],
        best_rejected=best_rejected,
    )
