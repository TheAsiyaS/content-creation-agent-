from app.feeds import parse_feed

RSS = """<?xml version="1.0"?><rss version="2.0"><channel><title>t</title>
<item><title>How agents plan</title><link>https://huggingface.co/blog/plan</link>
<pubDate>Fri, 04 Dec 2026 10:00:00 GMT</pubDate><description>&lt;p&gt;A &lt;b&gt;guide&lt;/b&gt; to planning&lt;/p&gt;</description></item>
<item><title></title><link>https://x.com/no-title</link></item>
</channel></rss>"""


def test_parse_feed_cleans_html_and_tags_source():
    items = parse_feed(RSS)
    assert len(items) == 1                    # item without title dropped
    a = items[0]
    assert a.snippet == "A guide to planning"
    assert a.source_type == "engineering"
    assert a.published.startswith("2026-12-04T10:00:00")
