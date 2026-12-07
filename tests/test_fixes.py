"""Tests for the post-review fixes."""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pytest

from agent.common.config import CompanionConfig
from agent.common.redact import redact_sensitive
from agent.memory import db as db_mod
from agent.memory.episodic import Journal


def test_redact_otp_codes():
    assert "[CODE-REDACTED]" in redact_sensitive("Your verification code is 483920")
    assert "[CODE-REDACTED]" in redact_sensitive("123456 is your one-time passcode")
    assert "[LINK-REDACTED]" in redact_sensitive("Reset: https://acme.com/reset?token=xyz")
    # ordinary text is untouched
    assert redact_sensitive("Meeting at 3pm about Q4") == "Meeting at 3pm about Q4"


def test_redact_bare_number_kept():
    # a bare number with no code-context should NOT be redacted (avoid over-masking)
    assert "42" in redact_sensitive("There are 42 items in the cart")


@pytest.mark.asyncio
async def test_mail_no_db_access_in_worker(tmp_path, monkeypatch):
    """MailSense._fetch_new_sync must not touch the DB (it runs in a worker thread)."""
    from agent.senses.mail import MailSense

    conn = db_mod.connect(tmp_path / "m.sqlite")
    journal = Journal(conn)
    cfg = CompanionConfig(mail_enabled=True)
    mail = MailSense(cfg, journal)

    # Simulate the IMAP layer: first run pins cursor, no items.
    monkeypatch.setattr(mail, "_fetch_new_sync", lambda cursor: ([], 100) if cursor is None else ([], None))
    out = await mail.poll()
    assert out == []
    assert mail._get_cursor() == 100  # cursor persisted on the loop thread

    # Second run: return an item; it must be journaled (redacted).
    from agent.senses.mail import MailItem
    monkeypatch.setattr(mail, "_fetch_new_sync",
                        lambda cursor: ([MailItem(101, "bank@x.com", "code 999888", "date")], 101))
    out = await mail.poll()
    assert len(out) == 1
    row = conn.execute("SELECT content FROM events WHERE kind='mail'").fetchone()
    assert "[CODE-REDACTED]" in row["content"]  # subject OTP masked before storage
    conn.close()


def test_logging_shares_one_handler_per_file():
    from agent.common import logging_setup
    a = logging_setup.get_logger("companion.test.a", "shared_test.log")
    b = logging_setup.get_logger("companion.test.b", "shared_test.log")
    handlers = {id(h) for h in a.handlers} & {id(h) for h in b.handlers}
    assert handlers  # the two loggers share the same handler instance


def test_scheduler_schedule_once_dedup():
    from agent.scheduler import Scheduler

    async def noop() -> None:
        pass

    s = Scheduler(CompanionConfig())
    assert s.schedule_once("self-wakeup", 300, noop) is True
    assert s.schedule_once("self-wakeup", 300, noop) is False  # already pending
