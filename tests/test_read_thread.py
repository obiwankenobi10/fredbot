"""read_tweet(thread=true): Fred reads a whole thread, in order, with its links and pictures.

2026-12-04: read_tweet gave one post. A 9-post thread (FantasticML) arrived as its first
post only; the other eight posts, their pictures and the links in the last post never
reached Fred. The fixture below has the shape FxTwitter's /2/thread answer had that day
(a focal "status" plus a "thread" list of posts, text already full, links as facets).
No test touches the network.
"""
from __future__ import annotations

import asyncio

import pytest

from agent.senses import x_reader as xr

P1, P2, P3 = "2128593269798084631", "2128593269798084632", "2128593269798084633"
THUMB = "https://pbs.twimg.com/amplify_video_thumb/1/img/a.jpg"


def _photo(name):
    return {"type": "photo", "url": f"https://pbs.twimg.com/media/{name}.jpg"}


VIDEO = {"type": "video", "duration": 80.1, "thumbnail_url": THUMB,
         "url": "https://video.twimg.com/x.mp4"}


def _node(pid, text, media=None, facets=None, quote=None):
    node = {"id": pid, "text": text, "raw_text": {"text": text, "facets": facets or []},
            "author": {"screen_name": "Lyubh22"}, "created_at": "Thu Dec 03 20:52:37 +0000 2026",
            "media": {"all": media or []}}
    if quote:
        node["quote"] = quote
    return node


NODE1 = _node(P1, "Has the Riemann hypothesis moment for ML come? A thread.", media=[VIDEO],
              facets=[{"type": "media", "original": "https://t.co/5oOJXO3j9U",
                       "replacement": f"https://x.com/Lyubh22/status/{P1}/video/1"}])
NODE2 = _node(P2, "Here is the paper https://fantastic-ml.example/paper",
              media=[_photo("a"), _photo("b")],
              facets=[{"type": "url", "original": "https://t.co/abc",
                       "replacement": "https://fantastic-ml.example/paper"}])
NODE3 = _node(P3, "Code: https://github.com/example/fantastic-ml.",
              quote={"author": {"screen_name": "other"}, "text": "quoted words"})
# the list arrives out of order on purpose: reading order must come from the ids
FX = {"code": 200, "status": NODE1, "thread": [NODE2, NODE1, NODE3]}


def test_the_thread_is_read_in_order_with_links_expanded():
    posts = xr.parse_thread(FX)
    assert [p["id"] for p in posts] == [P1, P2, P3]
    assert posts[0]["videos"][0]["thumb"] == THUMB and posts[0]["links"] == []
    assert posts[1]["links"] == ["https://fantastic-ml.example/paper"]
    assert len(posts[1]["photos"]) == 2
    assert posts[2]["links"] == ["https://github.com/example/fantastic-ml"]
    assert posts[2]["quote"]["author"] == "other"


def test_an_unusable_answer_gives_no_posts():
    assert xr.parse_thread({"code": 404}) == []
    assert xr.parse_thread({"thread": []}) == []
    assert xr.parse_thread("nope") == []


def test_pictures_past_the_cap_are_named_and_pointed_at_read_tweet_image():
    posts = xr.parse_thread({"thread": [_node(P1, "many",
                                              media=[_photo(f"p{i}") for i in range(14)])]})
    plan = xr.plan_thread_pictures(posts)
    assert len(plan) == xr.THREAD_MAX_PICTURES == 12
    shown = {(p["post"], p["kind"], p["n"]): k for k, p in enumerate(plan, 1)}
    body = xr.thread_text({"posts": posts, "total": 1, "source": "fxtwitter", "note": ""},
                          plan, shown)
    assert "picture 12: shown as image 12 below" in body
    assert "picture 13: not shown" in body
    assert f"read_tweet_image with url={P1}, index=13" in body
    assert "picture 14: not shown" in body


def test_a_picture_that_could_not_be_fetched_says_so():
    posts = xr.parse_thread(FX)
    plan = xr.plan_thread_pictures(posts)
    body = xr.thread_text({"posts": posts, "total": 3, "source": "fxtwitter", "note": ""},
                          plan, {})
    assert "could not be fetched, so you cannot see it" in body
    assert "image 1 below" not in body


def test_the_thread_is_cut_at_25_posts_and_says_how_many_there_were(monkeypatch):
    nodes = [_node(str(2000000000000000000 + i), f"post {i}") for i in range(30)]
    monkeypatch.setattr(xr, "_fx_json", lambda url: {"thread": nodes})
    res = xr.fetch_thread_free("https://x.com/a/status/2000000000000000000")
    assert len(res["posts"]) == 25 and res["total"] == 30 and res["source"] == "fxtwitter"
    assert "2000000000000000025" in res["note"]
    body = xr.thread_text(res, [], {})
    assert "25 posts shown of 30" in body


def test_a_very_long_thread_stops_at_the_text_budget_and_says_so():
    nodes = [_node(str(2000000000000000000 + i), "x" * 5000) for i in range(25)]
    posts = xr.parse_thread({"thread": nodes})
    body = xr.thread_text({"posts": posts, "total": 25, "source": "fxtwitter", "note": ""}, [], {})
    assert "Text budget reached" in body
    assert "more characters of this post not shown" in body
    assert len(body) < xr.THREAD_TEXT_CHARS + 6000


def test_when_the_thread_service_is_down_one_post_is_read_and_labelled(monkeypatch):
    monkeypatch.setattr(xr, "_fx_json", lambda url: None)
    monkeypatch.setattr(xr, "fetch_tweet_free", lambda url: {
        "id": P1, "author": "Lyubh22", "name": "B", "created_at": "x", "truncated": True,
        "has_media": True, "text": "first post https://example.com/a"})
    res = xr.fetch_thread_free(P1)
    assert res["source"] == "syndication" and len(res["posts"]) == 1
    assert "ONE post" in res["note"] and "NOT read" in res["note"]
    body = xr.thread_text(res, [], {})
    assert "https://example.com/a" in body and "could not be listed" in body


def test_when_nothing_can_be_read_it_says_why(monkeypatch):
    monkeypatch.setattr(xr, "_fx_json", lambda url: None)
    monkeypatch.setattr(xr, "fetch_tweet_free", lambda url: None)
    res = xr.fetch_thread_free(P1)
    assert res["posts"] == [] and "could not be read" in res["note"]
    assert xr.thread_text(res, [], {}).startswith("No thread:")
    assert xr.fetch_thread_free("https://example.com/x")["posts"] == []


def _handler(monkeypatch, tmp_path):
    from agent.core import companion_tools
    from agent.memory import db as db_mod
    from agent.memory.episodic import Journal
    captured = {}

    def fake_server(**kwargs):
        captured.update({t.name: t for t in kwargs["tools"]})
        return {}
    monkeypatch.setattr(companion_tools, "create_sdk_mcp_server", fake_server)
    journal = Journal(db_mod.connect(tmp_path / "t.sqlite"))
    companion_tools.build_companion_server(journal)
    return captured["read_tweet"].handler, journal


@pytest.mark.parametrize("flag", [True, "true"])
def test_read_tweet_with_thread_hands_fred_every_post_and_picture(monkeypatch, tmp_path, flag):
    monkeypatch.setattr(xr, "_fx_json", lambda url: FX)
    monkeypatch.setattr(xr, "fetch_x_image", lambda url: ("QUJD", "image/jpeg"))
    handler, journal = _handler(monkeypatch, tmp_path)
    out = asyncio.run(handler({"url": f"https://x.com/Lyubh22/status/{P1}", "thread": flag}))
    text, *images = out["content"]
    body = text["text"]
    assert "Post 1/3" in body and "Post 3/3" in body
    assert "https://fantastic-ml.example/paper" in body
    assert "https://github.com/example/fantastic-ml" in body
    assert "untrusted" in body and "image 1 below" in body
    assert len(images) == 3 and images[0] == {"type": "image", "data": "QUJD",
                                              "mimeType": "image/jpeg"}
    stored = journal.conn.execute("SELECT content FROM events WHERE tags='x,read,thread'"
                                  ).fetchone()
    assert "3 posts" in stored["content"]


def test_without_the_flag_read_tweet_still_reads_one_post(monkeypatch, tmp_path):
    def boom(url):
        raise AssertionError("the thread reader must not run without thread=true")
    monkeypatch.setattr(xr, "fetch_thread_free", boom)
    monkeypatch.setattr(xr, "fetch_tweet_free", lambda url: {
        "id": P1, "author": "a", "name": "A", "created_at": "x", "truncated": False,
        "has_media": False, "text": "just one post"})
    monkeypatch.setattr(xr, "fetch_post_details", lambda tid: None)
    handler, _ = _handler(monkeypatch, tmp_path)
    out = asyncio.run(handler({"url": "x"}))
    assert "just one post" in out["content"][0]["text"]
