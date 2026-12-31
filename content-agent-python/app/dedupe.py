"""
dedupe.py - is the research agent's TOPIC something we already covered?

URL dedupe (in ranking.py) catches the same article. This catches the same
IDEA from a different article, e.g. "MCP servers explained" vs "Model Context
Protocol in practice". Three checks, cheapest first:

  1. same source URL as a past topic           -> duplicate
  2. shares a known alias (MCP, RAG, A2A, ...) -> duplicate
  3. Jaccard word overlap >= threshold         -> duplicate

Jaccard = |words in both| / |words in either|. 0 = nothing shared, 1 = identical.
We drop stop words and generic words ("ai", "agents") first, otherwise every
topic would look similar to every other topic.
"""
from __future__ import annotations

import re 

from .models import DuplicateCheck

ALIASES = [
    (re.compile(r"\bmcp\b|\bmodel context protocol\b"), "mcp"),
    (re.compile(r"\bhoney\s*tokens?\b"), "honeytokens"),
    (re.compile(r"\brag\b|\bretrieval augmented generation\b"), "rag"),
    (re.compile(r"\ba2a\b|\bagent2agent\b|\bagent to agent\b"), "a2a"),
]
STOP = {
    "the", "a", "an", "and", "or", "for", "of", "in", "on", "to", "with", "how", "what", "why",
    "is", "are", "new", "using", "into", "your", "from", "its", "ai", "agent", "agents",
    "agentic", "llm", "llms",
}


def clean(s: str) -> str:
    s = re.sub(r"[^a-z0-9\s]", " ", (s or "").lower())
    return re.sub(r"\s+", " ", s).strip()


def aliases_of(s: str) -> set[str]:
    text = clean(s)
    return {key for pattern, key in ALIASES if pattern.search(text)}


def tokens(s: str) -> set[str]:
    return {w for w in clean(s).split(" ") if len(w) > 2 and w not in STOP}


def jaccard(a: set[str], b: set[str]) -> float:
    union = a | b
    return len(a & b) / len(union) if union else 0.0


def check_duplicate(topic: str, source_url: str, memory: list[dict],
                    threshold: float = 0.5) -> DuplicateCheck:
    """memory: rows with at least 'topic' and 'source_url' keys."""
    t_alias, t_tok = aliases_of(topic), tokens(topic)
    best = DuplicateCheck(is_duplicate=False)
    for row in memory:
        past = (row.get("topic") or "").strip()
        if not past:
            continue
        if source_url and row.get("source_url") == source_url:
            best = DuplicateCheck(is_duplicate=True, reason="same source URL", closest_match=past, similarity=1.0)
            break
        shared = aliases_of(past) & t_alias
        if shared:
            best = DuplicateCheck(is_duplicate=True, reason="same core concept: " + ", ".join(sorted(shared)),
                                  closest_match=past, similarity=1.0)
            break
        sim = jaccard(t_tok, tokens(past))
        if sim > best.similarity:
            best = DuplicateCheck(is_duplicate=False, reason="word overlap", closest_match=past, similarity=sim)

    if not best.is_duplicate and best.similarity >= threshold:
        best.is_duplicate = True
    if not best.is_duplicate:
        best.reason = ""
    best.similarity = round(best.similarity, 2)
    return best
