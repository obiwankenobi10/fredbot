"""The login watchdog. Context: Fred's login expired 2026-09-27 23:36 and it was unable to
think for ~47 hours — 52 failed wakings — without telling anyone. It looked dead."""
from __future__ import annotations

import asyncio
import inspect
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pytest

from agent.core import auth_watch as aw
from agent.memory import db as db_mod


class FakeTelegram:
    def __init__(self, deliver: bool = True) -> None:
        self.deliver = deliver
        self.sent: list[str] = []

    async def send(self, text: str) -> bool:
        if self.deliver:
            self.sent.append(text)
        return self.deliver


@pytest.fixture()
def conn(tmp_path):
    c = db_mod.connect(tmp_path / "w.sqlite")
    yield c
    c.close()


@pytest.fixture(autouse=True)
def shared_login(monkeypatch):
    """These tests describe the shared-login case; never read the real Locker."""
    monkeypatch.setattr(aw, "_has_own_token", lambda: False)


def run(watch, down: bool) -> None:
    asyncio.run(watch(down))


def test_first_failure_tells_owner_how_to_fix_it(conn):
    tg = FakeTelegram()
    run(aw.AuthWatch(conn, tg.send), down=True)
    assert len(tg.sent) == 1
    assert "claude /login" in tg.sent[0]


def test_with_its_own_token_the_alert_names_only_the_fix_that_works(conn, monkeypatch):
    """With its own token stored the CLI ignores the shared login, so 'claude /login'
    cannot help: recommending it would send the owner down a dead end."""
    monkeypatch.setattr(aw, "_has_own_token", lambda: True)
    tg = FakeTelegram()
    run(aw.AuthWatch(conn, tg.send), down=True)
    assert tg.sent == [aw.OWN_TOKEN_DOWN_TEXT]
    assert "--claude-token" in tg.sent[0] and "doesn't help" in tg.sent[0]


def test_hourly_retries_do_not_repeat_the_alert(conn):
    """The attention loop retried 26 times on 09-28 alone. One message, not 26."""
    tg = FakeTelegram()
    watch = aw.AuthWatch(conn, tg.send)
    for _ in range(26):
        run(watch, down=True)
    assert len(tg.sent) == 1


def test_an_undelivered_alert_is_retried_not_forgotten(conn):
    """If the send fails and we still mark it announced, the owner never hears at all."""
    tg = FakeTelegram(deliver=False)
    watch = aw.AuthWatch(conn, tg.send)
    run(watch, down=True)
    assert tg.sent == []
    tg.deliver = True
    run(watch, down=True)
    assert len(tg.sent) == 1, "the next failure must retry the undelivered alert"


def test_recovery_is_announced_with_the_outage_length(conn):
    tg = FakeTelegram()
    watch = aw.AuthWatch(conn, tg.send)
    run(watch, down=True)
    conn.execute("UPDATE kv SET value=? WHERE key=?", (str(time.time() - 47 * 3600),
                                                       aw.DOWN_SINCE_KEY))
    conn.commit()
    run(watch, down=False)
    assert len(tg.sent) == 2
    assert "back" in tg.sent[1] and "47 hours" in tg.sent[1]


def test_never_announce_a_fix_for_a_breakage_nobody_was_told_about(conn):
    tg = FakeTelegram(deliver=False)
    watch = aw.AuthWatch(conn, tg.send)
    run(watch, down=True)                       # alert never delivered
    tg.deliver = True
    run(watch, down=False)
    assert tg.sent == [], "a recovery message for an outage the owner never heard of is noise"


def test_state_is_cleared_after_recovery_so_the_next_outage_alerts_again(conn):
    tg = FakeTelegram()
    watch = aw.AuthWatch(conn, tg.send)
    run(watch, down=True)
    run(watch, down=False)
    run(watch, down=True)
    assert sum("claude /login" in m for m in tg.sent) == 2


def test_healthy_wakings_send_nothing(conn):
    tg = FakeTelegram()
    watch = aw.AuthWatch(conn, tg.send)
    for _ in range(10):
        run(watch, down=False)
    assert tg.sent == []


def test_a_restart_mid_outage_does_not_re_alert(conn):
    """State lives in kv: the supervisor restarting the agent must not spam the owner."""
    tg = FakeTelegram()
    run(aw.AuthWatch(conn, tg.send), down=True)
    run(aw.AuthWatch(conn, tg.send), down=True)       # a fresh process, same database
    assert len(tg.sent) == 1


# ------------------------------------------------------------- the brain chokepoint
def test_brain_reports_on_both_paths():
    """Every waking passes through Brain.waking, whichever component started it. If the
    alert lived in the runtime ledger instead, explore wakings — the 52 that failed —
    would bypass it, because attention.py records them itself."""
    from agent.core import brain
    # The waking itself returns the login state it learned and Brain.waking reports it once
    # the lock is released. Both paths are RUN in tests/test_brain_state.py
    # (test_a_failed_login_is_reported_and_names_the_fix,
    # test_every_finished_waking_tells_the_login_listener_it_is_up).
    src = inspect.getsource(brain.Brain.waking)
    assert "await self._report_auth(login)" in src


def test_a_broken_listener_never_breaks_a_waking():
    from agent.common.config import CompanionConfig
    from agent.core.brain import Brain

    async def explode(_down: bool) -> None:
        raise RuntimeError("telegram is on fire")

    b = Brain(CompanionConfig())          # not the owner's real settings file
    b.on_auth_change = explode
    asyncio.run(b._report_auth(True))           # must not raise
