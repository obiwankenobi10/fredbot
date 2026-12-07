"""The wake gate skips a waking only when nothing Fred could act on has changed, and
fails open (wakes) on any doubt."""
from __future__ import annotations

import asyncio
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pytest

from agent.common.config import CompanionConfig
from agent.common.lifecycle import RunState
from agent.core import attention as attention_mod
from agent.core import wake_gate
from agent.core.attention import Attention
from agent.memory import db as db_mod
from agent.memory.episodic import Journal


@pytest.fixture()
def journal(tmp_path):
    conn = db_mod.connect(tmp_path / "g.sqlite")
    yield Journal(conn)
    try:
        conn.close()
    except Exception:  # noqa: BLE001
        pass


def _add_feed(journal, n, start=0):
    with journal.conn:
        for i in range(start, start + n):
            journal.conn.execute(
                "INSERT INTO feed_items(ts, source, ext_id, title) VALUES (?,?,?,?)",
                (time.time(), "arxiv", f"g{i}", "t"))


def test_no_baseline_wakes(journal):
    d = wake_gate.check(journal.conn)
    assert d.wake and "no usable baseline" in d.reasons[0]


def test_equal_state_skips(journal):
    wake_gate.record_baseline(journal.conn)
    d = wake_gate.check(journal.conn)
    assert not d.wake
    assert "nothing new" in d.reasons[0]


def test_small_feed_delta_skips_large_wakes(journal):
    wake_gate.record_baseline(journal.conn)
    _add_feed(journal, wake_gate.FEED_DELTA_MIN - 1)
    assert not wake_gate.check(journal.conn).wake
    _add_feed(journal, 1, start=500)
    d = wake_gate.check(journal.conn)
    assert d.wake and "new feed items" in " ".join(d.reasons)


def test_new_exchange_wakes(journal):
    wake_gate.record_baseline(journal.conn)
    journal.record("exchange", "the owner: hi | Me: hello", provenance="user-said")
    d = wake_gate.check(journal.conn)
    assert d.wake and "last_exchange_id" in " ".join(d.reasons)


def test_approval_pending_or_decided_wakes(journal):
    wake_gate.record_baseline(journal.conn)
    with journal.conn:
        journal.conn.execute(
            "INSERT INTO approvals(id, ts, action_kind, spec) VALUES (?,?,?,?)",
            ("a1", time.time(), "code_change", "{}"))
    assert wake_gate.check(journal.conn).wake
    wake_gate.record_baseline(journal.conn)
    assert not wake_gate.check(journal.conn).wake
    with journal.conn:
        journal.conn.execute("UPDATE approvals SET status='approved' WHERE id='a1'")
    d = wake_gate.check(journal.conn)
    assert d.wake and "approvals_pending" in " ".join(d.reasons)


def test_bet_coming_due_wakes(journal):
    now = time.time()
    with journal.conn:
        journal.conn.execute(
            "INSERT INTO bets(ts, kind, subject, claim, metric, predicted, horizon_ts, resolver)"
            " VALUES (?,?,?,?,?,?,?,?)",
            (now, "prediction", "s", "c", "m", 0.5, now + 100, "r"))
    wake_gate.record_baseline(journal.conn, now=now)
    assert not wake_gate.check(journal.conn, now=now + 10).wake
    d = wake_gate.check(journal.conn, now=now + 200)
    assert d.wake and "bets_due" in " ".join(d.reasons)


def test_queue_folder_change_wakes(journal):
    wake_gate.record_baseline(journal.conn, queue_sig=[5, 1000])
    assert not wake_gate.check(journal.conn, queue_sig=[5, 1000]).wake
    assert wake_gate.check(journal.conn, queue_sig=[5, 2000]).wake
    # no signature available (None) never counts as a change
    assert not wake_gate.check(journal.conn, queue_sig=None).wake


def test_queue_signature_counts_files(tmp_path):
    assert wake_gate.queue_signature(tmp_path) == [0, 0]
    (tmp_path / "a.md").write_text("x", encoding="utf-8")
    sig = wake_gate.queue_signature(tmp_path)
    assert sig[0] == 1 and sig[1] > 0
    assert wake_gate.queue_signature(tmp_path / "missing") == [0, 0]


def test_own_writes_before_baseline_are_not_news(journal):
    """Fred queued items and consumed feed during the waking; baseline comes after."""
    _add_feed(journal, 30)
    journal.record("exchange", "x", provenance="user-said")
    wake_gate.record_baseline(journal.conn)
    assert not wake_gate.check(journal.conn).wake


def test_heartbeat_after_max_skips(journal):
    wake_gate.record_baseline(journal.conn)
    for _ in range(wake_gate.MAX_CONSECUTIVE_SKIPS):
        assert not wake_gate.check(journal.conn).wake
    d = wake_gate.check(journal.conn)
    assert d.wake and "heartbeat" in d.reasons[0]
    wake_gate.record_baseline(journal.conn)          # a real waking resets the counter
    assert not wake_gate.check(journal.conn).wake


def test_stale_baseline_wakes(journal):
    t0 = time.time()
    wake_gate.record_baseline(journal.conn, now=t0)
    d = wake_gate.check(journal.conn, now=t0 + wake_gate.MAX_BASELINE_AGE + 60)
    assert d.wake and "older than 12h" in " ".join(d.reasons)


def test_corrupt_baseline_wakes(journal):
    with journal.conn:
        journal.conn.execute("INSERT INTO kv(key,value) VALUES(?,?)",
                             (wake_gate.SNAPSHOT_KEY, "{not json"))
    assert wake_gate.check(journal.conn).wake
    with journal.conn:
        journal.conn.execute("UPDATE kv SET value=? WHERE key=?",
                             ('{"taken_at": 1}', wake_gate.SNAPSHOT_KEY))
    assert wake_gate.check(journal.conn).wake        # missing fields


def test_gate_error_fails_open(journal):
    journal.conn.close()
    d = wake_gate.check(journal.conn)
    assert d.wake and "gate error" in d.reasons[0]
    wake_gate.record_baseline(journal.conn)          # must not raise


# ------------------------------------------------------------- wired into the tick
def _attention(journal, monkeypatch):
    monkeypatch.setattr(attention_mod.lifecycle, "get_state", lambda: RunState.RUNNING)
    monkeypatch.setattr(wake_gate, "queue_signature", lambda *a, **k: None)

    class _Drives:                                    # always above the wake threshold
        def dominant(self):
            return ("curiosity", 9.0)

        def as_text(self):
            return "stub"

    monkeypatch.setattr(attention_mod, "compute_drives", lambda j, c: _Drives())
    att = Attention.__new__(Attention)
    att.journal = journal
    att.cfg = CompanionConfig(yield_mode=False)
    att.last_waking = 0.0
    att._yield_deferrals = 0
    att.calls = 0

    async def fake_waking(drives, energy):
        att.calls += 1
        return True          # it ran (a waking that failed records no baseline)

    att._free_waking = fake_waking
    return att


def test_tick_skips_second_waking_until_something_changes(journal, monkeypatch):
    att = _attention(journal, monkeypatch)
    asyncio.run(att._tick())
    assert att.calls == 1                             # no baseline yet: wakes
    att.last_waking = 0.0
    asyncio.run(att._tick())
    assert att.calls == 1                             # nothing changed: skipped
    assert att.last_waking > time.time()              # and it will not re-check every tick
    att.last_waking = 0.0
    journal.record("exchange", "the owner: hi", provenance="user-said")
    asyncio.run(att._tick())
    assert att.calls == 2                             # the owner spoke: wakes


def test_tick_wiring_in_source():
    src = (Path(__file__).resolve().parents[1] / "agent" / "core" / "attention.py").read_text(
        encoding="utf-8")
    assert "wake_gate.check(" in src
    assert src.index("wake_gate.check(") < src.index("await self._free_waking(")
    assert src.index("await self._free_waking(") < src.index("wake_gate.record_baseline(")
