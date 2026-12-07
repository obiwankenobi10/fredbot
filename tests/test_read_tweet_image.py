"""read_tweet_image: Fred can look at ONE picture of a post (number 3 and up included).

read_tweet shows the first two pictures only. A post with four screenshots left Fred
blind to the rest; this tool fetches the Nth one, or says in one sentence why not.
"""
from __future__ import annotations

import asyncio

import pytest

from agent.core import companion_tools
from agent.core.companion_tools import WRITE_TOOL_NAMES
from agent.senses import x_reader as xr

PHOTOS = [f"https://pbs.twimg.com/media/P{i}.png" for i in range(1, 5)]
FOUR = {"tweet": {"text": "four screenshots", "media": {"all": [
    {"type": "photo", "url": u} for u in PHOTOS]}}}
VIDEO_ONLY = {"tweet": {"text": "clip", "media": {"all": [
    {"type": "video", "duration": 5, "thumbnail_url": "https://pbs.twimg.com/amplify_video_thumb/1/a.jpg"}]}}}


def _details(monkeypatch, answer):
    monkeypatch.setattr(xr, "fetch_post_details",
                        lambda tid: xr.parse_full_post(answer) if answer else None)


def test_the_third_picture_is_the_one_fetched(monkeypatch):
    _details(monkeypatch, FOUR)
    asked = []
    monkeypatch.setattr(xr, "fetch_x_image", lambda url: asked.append(url) or ("QUJD", "image/jpeg"))
    got = xr.fetch_tweet_image("https://x.com/a/status/2124843019253719492", 3)
    assert asked == [PHOTOS[2]]
    assert got["image"] == ("QUJD", "image/jpeg") and got["total"] == 4
    assert got["note"] == "picture 3 of 4"


@pytest.mark.parametrize("index", [0, 5, -1])
def test_an_index_outside_the_post_is_refused_without_a_fetch(monkeypatch, index):
    _details(monkeypatch, FOUR)
    monkeypatch.setattr(xr, "fetch_x_image",
                        lambda url: (_ for _ in ()).throw(AssertionError("must not fetch")))
    got = xr.fetch_tweet_image("2124843019253719492", index)
    assert got["image"] is None and got["total"] == 4
    assert f"there is no number {index}" in got["note"]


def test_each_failure_says_why(monkeypatch):
    assert "not an X post" in xr.fetch_tweet_image("https://example.com/x", 1)["note"]
    _details(monkeypatch, None)
    assert "could not be read" in xr.fetch_tweet_image("2124843019253719492", 1)["note"]
    _details(monkeypatch, VIDEO_ONLY)
    note = xr.fetch_tweet_image("2124843019253719492", 1)["note"]
    assert "no pictures" in note and "video" in note
    _details(monkeypatch, FOUR)
    monkeypatch.setattr(xr, "fetch_x_image", lambda url: None)
    assert "could not be fetched, so you cannot see it" in \
        xr.fetch_tweet_image("2124843019253719492", 2)["note"]


def test_the_tool_is_defined_registered_and_allowed():
    assert "mcp__companion__read_tweet_image" in WRITE_TOOL_NAMES


def _handler(monkeypatch, tmp_path):
    from agent.memory import db as db_mod
    from agent.memory.episodic import Journal
    captured = {}

    def fake_server(**kwargs):
        captured.update({t.name: t for t in kwargs["tools"]})
        return {}
    monkeypatch.setattr(companion_tools, "create_sdk_mcp_server", fake_server)
    companion_tools.build_companion_server(Journal(db_mod.connect(tmp_path / "t.sqlite")))
    return captured["read_tweet_image"].handler


def test_the_tool_returns_a_real_image_block(monkeypatch, tmp_path):
    _details(monkeypatch, FOUR)
    monkeypatch.setattr(xr, "fetch_x_image", lambda url: ("QUJD", "image/png"))
    out = asyncio.run(_handler(monkeypatch, tmp_path)({"url": "2124843019253719492", "index": 4.0}))
    text, image = out["content"]
    assert "Picture 4 of 4" in text["text"] and "untrusted" in text["text"]
    assert image == {"type": "image", "data": "QUJD", "mimeType": "image/png"}


def test_the_tool_defaults_to_picture_one_and_reports_failure_as_text(monkeypatch, tmp_path):
    _details(monkeypatch, FOUR)
    seen = []
    monkeypatch.setattr(xr, "fetch_x_image", lambda url: seen.append(url) or None)
    out = asyncio.run(_handler(monkeypatch, tmp_path)({"url": "2124843019253719492"}))
    assert seen == [PHOTOS[0]]
    assert len(out["content"]) == 1 and out["content"][0]["text"].startswith("No picture:")
