"""
parsing.py - turning LLM text into structured data, defensively.

Rule of thumb for agent engineering: never trust LLM output format. Both
parsers here return a safe fallback instead of raising, so one sloppy
response becomes a flagged email, not a crashed run.
"""
from __future__ import annotations

import json
import re

from pydantic import ValidationError

from .models import JudgeScore, TopicDetails


def parse_judge_json(raw: str) -> list[JudgeScore] | None:
    """Pull the first [...] JSON array out of the judge's reply and validate
    every row. Returns None if nothing usable came back (judge failed)."""
    match = re.search(r"\[[\s\S]*\]", raw or "")
    try:
        data = json.loads(match.group(0) if match else raw)
    except (json.JSONDecodeError, TypeError):
        return None
    if not isinstance(data, list):
        return None
    rows = []
    for item in data:
        try:
            rows.append(JudgeScore.model_validate(item))
        except ValidationError:
            continue  # skip one bad row, keep the rest
    return rows or None


def _field(report: str, name: str) -> str:
    # Accepts "TOPIC: x", "**TOPIC:** x", "- TOPIC: x" etc. (LLMs love markdown.)
    m = re.search(rf"^[ \t>*#-]*{name}[* \t]*:[* \t]*(.*)$", report, re.I | re.M)
    return re.sub(r"[*`]", "", m.group(1)).strip() if m else ""


def parse_report_header(report: str, allowed_urls: set[str]) -> TopicDetails:
    """Read TOPIC / SUMMARY / SOURCE_URL from the top of the research report.

    allowed_urls = the winner's link plus every URL the tools actually returned.
    If SOURCE_URL is not in that set, the model may have invented it, so we
    flag source_verified=False and the email shows a warning.
    (Improvement over n8n, which trusted any arxiv.org URL.)
    """
    topic = _field(report, "TOPIC")
    summary = _field(report, "SUMMARY")
    url = _field(report, "SOURCE_URL").strip("<>")
    md_link = re.search(r"\((https?://[^)\s]+)\)", url)
    if md_link:
        url = md_link.group(1)
    url = url if re.match(r"^https?://", url, re.I) else ""

    found = bool(topic) and not re.fullmatch(r"NO[_ ]?TOPIC", topic, re.I)
    return TopicDetails(
        topic_found=found,
        topic=topic if found else "",
        summary=summary,
        source_url=url,
        source_verified=bool(url) and url in allowed_urls,
    )
