from app.parsing import parse_judge_json, parse_report_header


def test_judge_json_inside_markdown_fence():
    raw = 'Sure!\n```json\n[{"id": 1, "educational": 4, "simplicity": 3, "real_life": 4, "novelty": 5, "trust": 4, "reason": "ok"}]\n```'
    rows = parse_judge_json(raw)
    assert rows and rows[0].educational == 4


def test_judge_garbage_returns_none():
    assert parse_judge_json("I cannot help with that") is None
    assert parse_judge_json('{"id": 1}') is None


def test_report_header_with_markdown_bold():
    report = "**TOPIC:** Tool calling\n**SUMMARY:** How models use tools.\nSOURCE_URL: [link](https://a.com/x)\n\nBody"
    t = parse_report_header(report, {"https://a.com/x"})
    assert t.topic_found and t.topic == "Tool calling"
    assert t.source_url == "https://a.com/x" and t.source_verified


def test_invented_source_url_is_not_verified():
    t = parse_report_header("TOPIC: X\nSUMMARY: y\nSOURCE_URL: https://made-up.com/p", {"https://a.com/x"})
    assert t.topic_found and not t.source_verified


def test_no_topic():
    assert not parse_report_header("TOPIC: NO_TOPIC\nSUMMARY: none", set()).topic_found
