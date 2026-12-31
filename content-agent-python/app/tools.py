"""
tools.py - the two tools the research agent can call: Wikipedia and arXiv.

Each tool is a normal Python function plus a JSON Schema the model reads to
know what arguments to send. Tools return small dicts (not raw HTML) so the
model gets clean data and we spend fewer tokens.

Security note: tool output is untrusted text from the internet. The prompts
tell the model to treat it as data, never as instructions (prompt-injection
defence), and the agent truncates it.
"""
from __future__ import annotations

import feedparser
import httpx

from .llm.base import Tool

HEADERS = {"User-Agent": "content-agent/1.0 (educational research bot)"}
TIMEOUT = 15.0


def wikipedia_search(query: str) -> dict:
    """Find the best Wikipedia page for `query` and return its summary."""
    with httpx.Client(timeout=TIMEOUT, headers=HEADERS) as c:
        hits = c.get("https://en.wikipedia.org/w/api.php", params={
            "action": "query", "list": "search", "srsearch": query, "srlimit": 1, "format": "json",
        }).json().get("query", {}).get("search", [])
        if not hits:
            return {"found": False, "query": query}
        title = hits[0]["title"]
        page = c.get(f"https://en.wikipedia.org/api/rest_v1/page/summary/{title.replace(' ', '_')}").json()
    return {
        "found": True,
        "title": page.get("title", title),
        "extract": (page.get("extract") or "")[:1500],
        "url": page.get("content_urls", {}).get("desktop", {}).get("page", ""),
    }


def arxiv_search(search_query: str) -> dict:
    """Search arXiv and return the top 3 papers (title, date, abstract, url)."""
    with httpx.Client(timeout=TIMEOUT, headers=HEADERS) as c:
        resp = c.get("https://export.arxiv.org/api/query", params={
            "search_query": search_query, "max_results": 3, "sortBy": "relevance", "sortOrder": "descending",
        })
        resp.raise_for_status()
    feed = feedparser.parse(resp.content)
    return {"papers": [{
        "title": " ".join(e.get("title", "").split()),
        "published": e.get("published", ""),
        "abstract": " ".join(e.get("summary", "").split())[:800],
        "url": e.get("link", ""),
    } for e in feed.entries]}


WIKIPEDIA = Tool(
    name="wikipedia_search",
    description="Look up a concept on Wikipedia. Returns the page summary and URL.",
    parameters={"type": "object",
                "properties": {"query": {"type": "string", "description": "Concept to look up, e.g. 'Retrieval-augmented generation'"}},
                "required": ["query"]},
    fn=wikipedia_search,
    max_calls=2,
)

ARXIV = Tool(
    name="arxiv_search",
    description="Search arXiv research papers. Call at most once.",
    parameters={"type": "object",
                "properties": {"search_query": {"type": "string",
                                                "description": "arXiv query, e.g. all:\"AI agents\" AND all:memory"}},
                "required": ["search_query"]},
    fn=arxiv_search,
    max_calls=1,   # enforced in code, not just asked for in the prompt
)

DEFAULT_TOOLS = [WIKIPEDIA, ARXIV]
