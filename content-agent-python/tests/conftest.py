"""Shared test helpers: fake articles and a fixed 'now' so recency is stable."""
from datetime import datetime, timedelta, timezone

import pytest

from app.models import Article

NOW = datetime(2026, 12, 6, 7, 0, tzinfo=timezone.utc)


def art(title, link, days_old=0, snippet="", source_type=None):
    from app.ranking import source_type as st
    return Article(title=title, link=link, published=(NOW - timedelta(days=days_old)).isoformat(),
                   snippet=snippet, source_type=source_type or st(link))


@pytest.fixture
def now():
    return NOW
