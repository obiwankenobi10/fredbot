"""Offline tests: drives, metabolism, and the attention loop's self-scheduling."""
from __future__ import annotations

import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pytest

from agent.common.config import CompanionConfig
from agent.core.attention import Attention
from agent.core.drives import WAKE_THRESHOLD, Energy, compute_drives, compute_energy
from agent.memory import db as db_mod
from agent.memory.episodic import Journal


@pytest.fixture()
def journal(tmp_path):
    conn = db_mod.connect(tmp_path / "a.sqlite")
    yield Journal(conn)
    conn.close()


def test_fresh_agent_is_restless_and_curious(journal):
    """With no history at all, restlessness/curiosity should push it to act."""
    d = compute_drives(journal, CompanionConfig())
    name, value = d.dominant()
    assert value >= WAKE_THRESHOLD, f"a never-woken agent should want to act, got {d.as_text()}"


def test_curiosity_rises_with_unread_material(journal):
    before = compute_drives(journal, CompanionConfig()).curiosity
    with journal.conn:
        for i in range(30):
            journal.conn.execute(
                "INSERT INTO feed_items(ts, source, ext_id, title) VALUES (?,?,?,?)",
                (time.time(), "arxiv", f"x{i}", "t"))
    assert compute_drives(journal, CompanionConfig()).curiosity > before


def test_drives_settle_after_activity(journal):
    """Acting recently should reduce the pressure to act again immediately."""
    journal.record_waking("explore", True, 0.01, 100, 100, 0)
    journal.record_waking("consolidation", True, 0.01, 100, 100, 0)
    journal.record("exchange", "talked", provenance="user-said")
    d = compute_drives(journal, CompanionConfig())
    assert d.restlessness < 0.2 and d.social < 0.6


def test_social_drive_rises_with_good_unshared_ideas(journal):
    journal.record("exchange", "hi", provenance="user-said")
    base = compute_drives(journal, CompanionConfig()).social
    with journal.conn:
        for i in range(3):
            journal.conn.execute("INSERT INTO ideas(ts, idea, score) VALUES (?,?,?)",
                                 (time.time(), f"idea {i}", 0.9))
    assert compute_drives(journal, CompanionConfig()).social > base


def test_conversation_does_not_starve_autonomy(journal):
    """Regression: chat once consumed 1.66M of a 2M budget and blocked the attention loop
    for 11 hours. The owner's wakings must not count against Fred's own energy."""
    cfg = CompanionConfig(daily_token_energy=100_000)
    journal.record_waking("chat", True, 1.0, 400_000, 50_000, 0)      # a long conversation
    journal.record_waking("introduction", True, 0.1, 5_000, 1_000, 0)
    e = compute_energy(journal, cfg)
    assert e.spent == 0, f"user-initiated wakings leaked into the energy budget ({e.spent})"
    assert e.can_act(), "a long conversation must not stop Fred from thinking"


def test_autonomous_wakings_do_count(journal):
    cfg = CompanionConfig(daily_token_energy=100_000)
    journal.record_waking("explore", True, 0.2, 30_000, 5_000, 0)
    journal.record_waking("ideation", True, 0.1, 10_000, 2_000, 0)
    assert compute_energy(journal, cfg).spent == 47_000


def test_energy_reserve_protects_chat(journal):
    """The reserve still applies to Fred's OWN spending."""
    cfg = CompanionConfig(daily_token_energy=100_000)
    journal.record_waking("explore", True, 1.0, 70_000, 10_000, 0)   # 80% spent
    e = compute_energy(journal, cfg)
    assert e.left == 20_000 and not e.can_act()   # below the 25% chat reserve


def test_energy_allows_action_when_plentiful(journal):
    e = compute_energy(journal, CompanionConfig(daily_token_energy=100_000))
    assert e.can_act() and e.fraction_left == 1.0


# ------------------------------------------------------- self-chosen next waking
@pytest.mark.parametrize("text,expected_minutes", [
    ('thoughts\nNEXT: {"minutes": 45, "why": "mid-thread", "condition": "none"}', 45),
    ('NOTHING\nNEXT: {"minutes": 5, "why": "too soon", "condition": "none"}', 10),    # clamped up
    ('NOTHING\nNEXT: {"minutes": 5000, "why": "too far", "condition": "none"}', 720),  # clamped down
    ("no next line at all", 90),                                                       # default
    ('NEXT: {broken json', 90),
])
def test_parse_next_wake(text, expected_minutes):
    minutes, _why, _cond = Attention._parse_next(text)
    assert minutes == expected_minutes


def test_parse_next_extracts_condition():
    _m, _w, cond = Attention._parse_next(
        'NEXT: {"minutes": 60, "why": "waiting", "condition": "feed_items>=20"}')
    assert cond == "feed_items>=20"


def test_condition_evaluation(journal):
    att = Attention.__new__(Attention)      # no brain needed for this check
    att.journal = journal
    assert att._condition_met("feed_items>=3") is False
    with journal.conn:
        for i in range(5):
            journal.conn.execute(
                "INSERT INTO feed_items(ts, source, ext_id, title) VALUES (?,?,?,?)",
                (time.time(), "arxiv", f"c{i}", "t"))
    assert att._condition_met("feed_items>=3") is True
    assert att._condition_met("nonsense") is False
