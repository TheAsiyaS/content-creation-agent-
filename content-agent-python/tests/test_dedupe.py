from app.dedupe import check_duplicate, jaccard, tokens

MEMORY = [
    {"topic": "Model Context Protocol explained", "source_url": "https://a.com/mcp"},
    {"topic": "Agent memory with vector stores", "source_url": "https://b.com/mem"},
]


def test_alias_catches_same_concept_with_different_words():
    r = check_duplicate("What MCP servers do", "https://new.com/x", MEMORY)
    assert r.is_duplicate and "mcp" in r.reason


def test_same_source_url_is_duplicate():
    r = check_duplicate("Totally new title", "https://b.com/mem", MEMORY)
    assert r.is_duplicate and r.reason == "same source URL"


def test_high_word_overlap_is_duplicate():
    r = check_duplicate("Agent memory using vector stores", "", MEMORY)
    assert r.is_duplicate and r.similarity >= 0.5


def test_fresh_topic_passes_and_reports_closest():
    r = check_duplicate("Evaluating tool-calling accuracy", "", MEMORY)
    assert not r.is_duplicate and r.reason == ""


def test_generic_words_are_ignored():
    # "ai agents" alone should not make two topics look the same
    assert tokens("AI agents for agentic LLM") == set()
    assert jaccard(set(), set()) == 0.0
