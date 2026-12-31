"""
feeds.py - fetch and clean the RSS feeds.

Each feed is fetched independently with a timeout. If one feed is down, we log
it and carry on with the others (n8n would fail the whole node). Only if ALL
feeds fail do we end up with zero articles, which the graph reports by email.
"""
from __future__ import annotations

import logging
import re
from datetime import datetime, timezone
from time import struct_time

import feedparser
import httpx

from .models import Article
from .ranking import source_type

log = logging.getLogger(__name__)
HEADERS = {"User-Agent": "content-agent/1.0 (+RSS reader)"}


def _iso(entry) -> str:
    t: struct_time | None = entry.get("published_parsed") or entry.get("updated_parsed")
    if not t:
        return ""
    return datetime(*t[:6], tzinfo=timezone.utc).isoformat()


def _snippet(entry) -> str:
    raw = entry.get("summary") or entry.get("description") or ""
    text = re.sub(r"<[^>]+>", " ", raw)          # strip HTML tags
    return re.sub(r"\s+", " ", text).strip()[:250]


def parse_feed(xml: str | bytes) -> list[Article]:
    parsed = feedparser.parse(xml)
    out = []
    for e in parsed.entries:
        title, link = (e.get("title") or "").strip(), (e.get("link") or "").strip()
        if title and link:
            out.append(Article(title=title, link=link, published=_iso(e),
                               snippet=_snippet(e), source_type=source_type(link)))
    return out


def fetch_all(urls: list[str], timeout: float = 20.0) -> tuple[list[Article], list[str]]:
    """Returns (articles, errors). errors lists feeds that failed, for the email."""
    articles: list[Article] = []
    errors: list[str] = []
    with httpx.Client(timeout=timeout, headers=HEADERS, follow_redirects=True) as client:
        for url in urls:
            try:
                resp = client.get(url)
                resp.raise_for_status()
                items = parse_feed(resp.content)
                log.info("feed ok: %s (%d items)", url[:60], len(items))
                articles.extend(items)
            except Exception as exc:  # noqa: BLE001 - one bad feed must not stop the run
                log.warning("feed failed: %s (%s)", url[:60], exc)
                errors.append(f"{url[:80]}: {exc}")
    return articles, errors
