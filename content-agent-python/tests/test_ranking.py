from app.models import JudgeScore
from app.ranking import dedupe, norm_title, norm_url, pick_winner, pre_score, shortlist, source_type
from tests.conftest import art


# ---------- normalisation ----------
def test_norm_url_strips_query_fragment_and_slash():
    assert norm_url("https://A.com/Post/?utm=x#top") == "https://a.com/post"


def test_norm_title_drops_publisher_suffix():
    assert norm_title("How RAG Works - The Verge") == norm_title("how rag works")


def test_source_type_by_domain():
    assert source_type("https://openai.com/news/x") == "official"
    assert source_type("https://huggingface.co/blog/x") == "engineering"
    assert source_type("https://arxiv.org/abs/1") == "research"
    assert source_type("https://news.google.com/x") == "news"
    assert source_type("https://random.blog/x") == "other"


# ---------- dedupe ----------
def test_dedupe_removes_urls_already_in_memory():
    items = [art("A", "https://x.com/a"), art("B", "https://x.com/b")]
    out = dedupe(items, used_urls={"https://x.com/a/?ref=1"})
    assert [a.title for a in out] == ["B"]


def test_dedupe_removes_same_title_within_batch():
    items = [art("How MCP works", "https://a.com/1"), art("How MCP Works - Medium", "https://b.com/2")]
    assert len(dedupe(items, set())) == 1


def test_dedupe_drops_items_without_link():
    assert dedupe([art("A", "")], set()) == []


# ---------- pre-score ----------
def test_recency_halves_every_three_days(now):
    fresh = pre_score(art("x", "https://random.blog/1", days_old=0), now)
    old = pre_score(art("x", "https://random.blog/1", days_old=3), now)
    assert round(fresh - old, 3) == round(0.35 * 0.5, 3)


def test_teaching_words_beat_funding_news(now):
    teach = art("How agent memory works: a guide", "https://random.blog/1")
    money = art("Startup raises $50M funding round", "https://random.blog/2")
    assert pre_score(teach, now) > pre_score(money, now)


def test_shortlist_keeps_top_n_with_ids(now):
    items = [art(f"Post {i}", f"https://random.blog/{i}", days_old=i) for i in range(20)]
    top = shortlist(items, now, keep_top=12)
    assert len(top) == 12
    assert [c.id for c in top] == list(range(1, 13))
    assert top[0].title == "Post 0"  # newest wins when everything else is equal


# ---------- pick winner ----------
def _cands(now):
    return shortlist([art("Guide to tool calling", "https://huggingface.co/blog/a"),
                      art("Company raises money", "https://news.google.com/b")], now)


def test_winner_must_clear_the_bar(now):
    cands = _cands(now)
    rows = [JudgeScore(id=1, educational=5, simplicity=4, real_life=4, novelty=5, trust=5, reason="great"),
            JudgeScore(id=2, educational=1, simplicity=3, real_life=1, novelty=3, trust=2, reason="news")]
    p = pick_winner(cands, rows)
    assert p.strong_candidate and p.winner.id == 1
    assert p.winner.final_score >= 0.6


def test_no_strong_topic_when_all_below_threshold(now):
    rows = [JudgeScore(id=1, educational=2, simplicity=2, real_life=2, novelty=2, trust=2),
            JudgeScore(id=2, educational=1, simplicity=1, real_life=1, novelty=1, trust=1)]
    p = pick_winner(_cands(now), rows)
    assert not p.strong_candidate and p.winner is None
    assert p.best_rejected  # the email shows what came closest


def test_low_novelty_blocks_even_high_score(now):
    rows = [JudgeScore(id=1, educational=5, simplicity=5, real_life=5, novelty=2, trust=5)]
    assert pick_winner(_cands(now), rows).winner is None


def test_judge_failure_falls_back_to_pre_score(now):
    p = pick_winner(_cands(now), judge_rows=None)
    assert p.strong_candidate and not p.judge_ok
    assert p.winner.id == 1  # best pre-score


def test_judge_score_clamps_bad_values():
    row = JudgeScore(id=1, educational="9", simplicity="abc", real_life=0, novelty=None, trust=3.7)
    assert (row.educational, row.simplicity, row.real_life, row.novelty, row.trust) == (5, 1, 1, 1, 3)
