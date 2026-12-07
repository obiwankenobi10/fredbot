"""Offline tests: X poster dry-run, caps, idempotency."""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pytest

from agent.actions.x_poster import XPoster, estimate_cost
from agent.common.config import CompanionConfig
from agent.memory import db as db_mod
from agent.memory.episodic import Journal

pytestmark = pytest.mark.asyncio


@pytest.fixture()
def poster(tmp_path):
    conn = db_mod.connect(tmp_path / "x.sqlite")
    yield XPoster(CompanionConfig(x_enabled=False, x_daily_post_cap=2), Journal(conn))
    conn.close()


def test_cost_estimate():
    assert estimate_cost("plain post") == 0.015
    assert estimate_cost("see https://example.com") == 0.20


def test_thread_cost_is_honest_about_not_saving_money():
    """A link in a reply costs the same $0.20 — the card must not imply it saves money,
    and should steer toward the first-page image instead."""
    from agent.actions.x_poster import estimate_thread_cost
    total, note = estimate_thread_cost("clean insight", "source: https://example.com")
    assert total == pytest.approx(0.215)          # 0.015 main + 0.200 reply
    assert "0.20" in note.replace("$", "")
    assert "image of the first page" in note      # the cheap alternative is surfaced
    # A single link post is cheaper than the split — the note must not claim otherwise.
    assert estimate_cost("insight https://example.com") == 0.20 < total


def test_thread_cost_single_post():
    from agent.actions.x_poster import estimate_thread_cost
    total, note = estimate_thread_cost("no link here", None)
    assert total == 0.015 and "single post" in note


async def test_reply_is_dry_run_and_counted(poster):
    out = await poster.post("main idea", reply_text="link: https://example.com")
    assert "DRY RUN" in out and "reply" in out
    assert "0.215" in out


async def test_thread_respects_daily_cap(poster):
    """A thread consumes TWO posts against the cap, not one."""
    await poster.post("first")                      # 1 used, cap is 2
    out = await poster.post("second", reply_text="https://example.com")   # needs 2 more
    assert "cap" in out


async def test_reply_included_in_idempotency_key(tmp_path):
    """Same main + same reply = duplicate; same main + different reply = new thread."""
    conn = db_mod.connect(tmp_path / "idem.sqlite")
    p = XPoster(CompanionConfig(x_enabled=False, x_daily_post_cap=20), Journal(conn))
    try:
        await p.post("same main", reply_text="https://a.com")
        assert "idempotency" in await p.post("same main", reply_text="https://a.com")
        assert "DRY RUN" in await p.post("same main", reply_text="https://b.com")
    finally:
        conn.close()


async def test_reply_length_validated(poster):
    with pytest.raises(ValueError):
        await poster.post("ok", reply_text="x" * 300)


async def test_dry_run_and_idempotency(poster):
    out = await poster.post("hello world")
    assert "DRY RUN" in out
    out2 = await poster.post("hello world")
    assert "idempotency" in out2


async def test_char_limit(poster):
    with pytest.raises(ValueError):
        await poster.post("x" * 300)


async def test_daily_cap(poster):
    await poster.post("post one")
    await poster.post("post two")
    out = await poster.post("post three")
    assert "cap" in out
