"""
models.py - the data shapes that flow through the pipeline.

We use Pydantic models so bad data fails loudly at the boundary. The most
important one is `JudgeScore`: the LLM returns JSON, and LLMs sometimes return
"6", "four" or nothing at all. Pydantic + a clamp turns that mess into
trusted integers 1-5, or rejects the row.
"""
from __future__ import annotations

from pydantic import BaseModel, Field, field_validator


class Article(BaseModel):
    """One item from an RSS feed, after cleaning."""
    title: str
    link: str
    published: str = ""          # ISO date string ("" if the feed had none)
    snippet: str = ""
    source_type: str = "other"   # official | engineering | research | news | other


class Candidate(Article):
    """An article that survived dedupe and got a cheap code pre-score."""
    id: int
    pre_score: float


SCORE_FIELDS = ("educational", "simplicity", "real_life", "novelty", "trust")


class JudgeScore(BaseModel):
    """One row of the LLM judge's JSON output, validated."""
    id: int
    educational: int = 1
    simplicity: int = 1
    real_life: int = 1
    novelty: int = 1
    trust: int = 1
    reason: str = ""

    @field_validator(*SCORE_FIELDS, mode="before")
    @classmethod
    def clamp_1_to_5(cls, v):
        # Same as the JS clamp: anything weird becomes 1, then clamp to 1..5.
        try:
            v = int(float(v))
        except (TypeError, ValueError):
            v = 1
        return max(1, min(5, v))

    @field_validator("reason", mode="before")
    @classmethod
    def short_reason(cls, v):
        return str(v or "")[:200]


class RankedCandidate(Candidate):
    """A candidate after combining judge scores with the pre-score."""
    judged: bool = False
    scores: dict[str, int] | None = None
    reason: str = ""
    final_score: float = 0.0


class Pick(BaseModel):
    """Result of the winner-selection step."""
    strong_candidate: bool
    judge_ok: bool
    winner: RankedCandidate | None = None
    runners_up: list[str] = Field(default_factory=list)
    best_rejected: str | None = None


class TopicDetails(BaseModel):
    """What we parse out of the research agent's report header."""
    topic_found: bool
    topic: str = ""
    summary: str = ""
    source_url: str = ""
    source_verified: bool = False


class DuplicateCheck(BaseModel):
    is_duplicate: bool
    reason: str = ""
    closest_match: str = ""
    similarity: float = 0.0
