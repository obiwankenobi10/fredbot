"""read_tweet gives Fred the whole post and its pictures, and says plainly what it cannot.

2026-11-23: it passed on the first ~300 characters of a long post with no word that the
rest was missing, and "[post has an image/video]" for a picture that held the very prompt
the post promoted. These tests check what reaches Fred, not what the source mentions.
"""
from __future__ import annotations

import asyncio

import pytest

from agent.senses import x_reader as xr

# The shape FxTwitter returned for the post of 2026-11-23 (texts shortened).
FX_ANSWER = {
    "code": 200,
    "tweet": {
        "text": "SOMEONE LEAKED THE MASTER PROMPT ... Then read the full guide below",
        "is_note_tweet": True,
        "media": {"all": [{"type": "photo", "url":
                           "https://pbs.twimg.com/media/HXzzZxMXEAAxv0w.png?name=orig"}]},
        "quote": {"author": {"screen_name": "marfinxx"},
                  "text": "Stop letting unmanaged Claude Code runs fail at turn 14",
                  "article": {"title": "The Harness Is the Machine",
                              "preview_text": "A complete architectural guide"}},
    },
}
FX_VIDEO = {"tweet": {"text": "everyone is sleeping on this model", "media": {"all": [
    {"type": "video", "duration": 70.8,
     "thumbnail_url": "https://pbs.twimg.com/amplify_video_thumb/1/img/a.jpg"}]}}}
CUT_POST = {"id": "2124843019253719492", "author": "marfinxx", "name": "marfin",
            "created_at": "2026-11-23T12:30:28.000Z", "truncated": True, "has_media": True,
            "text": "SOMEONE LEAKED THE MASTER PROMPT ... (Opus 5.5 + Fable https://t.co/x"}


def test_the_full_answer_is_parsed():
    got = xr.parse_full_post(FX_ANSWER)
    assert got["text"].endswith("full guide below")
    assert got["photos"] == ["https://pbs.twimg.com/media/HXzzZxMXEAAxv0w.png?name=orig"]
    assert got["quote"]["author"] == "marfinxx"
    assert got["quote"]["article"]["title"] == "The Harness Is the Machine"
    v = xr.parse_full_post(FX_VIDEO)["videos"][0]
    assert v["seconds"] == pytest.approx(70.8) and v["thumb"].endswith("a.jpg")
    assert xr.parse_full_post({"code": 404, "message": "NOT_FOUND"}) is None


def test_pictures_come_only_from_xs_own_image_server(monkeypatch):
    def no_network(*a, **k):
        raise AssertionError("must not fetch")
    monkeypatch.setattr("urllib.request.urlopen", no_network)
    for url in ("https://evil.example/media/x.png", "http://pbs.twimg.com/media/x.png",
                "https://pbs.twimg.com.evil.example/media/x.png"):
        assert xr.fetch_x_image(url) is None


def test_a_cut_post_says_so_and_an_unseen_picture_says_so():
    body = xr.post_text(CUT_POST, None, pictures_shown=0, frame_shown=False)
    assert "[CUT: X gave only the first" in body and "tell the owner the rest was cut" in body
    assert "could not be fetched, so you cannot see it" in body


def test_the_whole_post_has_no_cut_label_and_names_what_is_attached():
    more = xr.parse_full_post(FX_ANSWER)
    body = xr.post_text(CUT_POST, more, pictures_shown=1, frame_shown=False)
    assert "CUT" not in body and body.count("full guide below") == 1
    assert "[1 picture attached: shown below." in body
    assert "It quotes a post by @marfinxx" in body and "The Harness Is the Machine" in body
    body0 = xr.post_text(CUT_POST, more, pictures_shown=0, frame_shown=False)
    assert "none could be fetched, so you cannot see them" in body0


def test_a_video_is_named_and_not_pretended_watched():
    more = xr.parse_full_post(FX_VIDEO)
    post = {**CUT_POST, "truncated": False, "text": "everyone is sleeping on this model"}
    body = xr.post_text(post, more, pictures_shown=0, frame_shown=True)
    assert "71-second video is attached. You cannot watch it; its opening frame" in body


def _read_tweet_handler(monkeypatch, journal):
    from agent.core import companion_tools
    captured = {}

    def fake_server(**kwargs):
        captured.update({t.name: t for t in kwargs["tools"]})
        return {}
    monkeypatch.setattr(companion_tools, "create_sdk_mcp_server", fake_server)
    companion_tools.build_companion_server(journal)
    return captured["read_tweet"].handler


@pytest.fixture
def journal(tmp_path):
    from agent.memory import db as db_mod
    from agent.memory.episodic import Journal
    return Journal(db_mod.connect(tmp_path / "t.sqlite"))


def test_read_tweet_hands_fred_the_whole_post_and_the_picture(monkeypatch, journal):
    monkeypatch.setattr(xr, "fetch_tweet_free", lambda url: dict(CUT_POST))
    monkeypatch.setattr(xr, "fetch_post_details", lambda tid: xr.parse_full_post(FX_ANSWER))
    monkeypatch.setattr(xr, "fetch_x_image", lambda url: ("QUJD", "image/jpeg"))
    out = asyncio.run(_read_tweet_handler(monkeypatch, journal)({"url": "x"}))
    text, image = out["content"]
    assert "full guide below" in text["text"] and "CUT" not in text["text"]
    assert image == {"type": "image", "data": "QUJD", "mimeType": "image/jpeg"}
    stored = journal.conn.execute("SELECT content FROM events WHERE tags='x,read'").fetchone()
    assert "SOMEONE LEAKED" in stored["content"]


def test_read_tweet_when_the_full_read_fails(monkeypatch, journal):
    """The incident itself: what Fred got on 23 Nov must now carry both labels."""
    monkeypatch.setattr(xr, "fetch_tweet_free", lambda url: dict(CUT_POST))
    monkeypatch.setattr(xr, "fetch_post_details", lambda tid: None)
    out = asyncio.run(_read_tweet_handler(monkeypatch, journal)({"url": "x"}))
    assert len(out["content"]) == 1
    body = out["content"][0]["text"]
    assert "[CUT:" in body and "you cannot see it" in body
