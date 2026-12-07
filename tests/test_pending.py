"""Work that waits is kept in the database (Gemini review C-10, C-13, P-07; roadmap step 9).

Reading sessions are in tests/test_reading_pace.py. Here: the servers Fred asked for, the
weekly and monthly jobs that are made up after a day the PC slept through, Telegram's
waiting messages, and the answer to a /command that does not exist (P-15).
"""
from __future__ import annotations

import asyncio
import datetime as dt
import sys
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pytest

from agent.common.config import CompanionConfig
from agent.core import pending
from agent.core.pending import CapabilityRequests, Periodic
from agent.interfaces import telegram_io
from agent.memory import db as db_mod


@pytest.fixture()
def conn(tmp_path):
    c = db_mod.connect(tmp_path / "p.sqlite")
    yield c
    c.close()


# ------------------------------------------------------------------ requested servers
def test_a_server_fred_asked_for_is_still_asked_for_after_a_restart(conn):
    first = CapabilityRequests(conn)
    first.add("sqlite-mcp", "to look at the ledger")
    first.add("sqlite-mcp", "again")
    first.add("github", "to read a repository")
    after = CapabilityRequests(conn)                       # a new process
    assert after.pop_all() == ["sqlite-mcp", "github"]
    assert after.pop_all() == [] and CapabilityRequests(conn).pop_all() == []


def test_requests_work_without_a_database_too():
    plain = CapabilityRequests()
    plain.add("github", "x")
    assert plain.pop_all() == ["github"]


# ------------------------------------------------------------------ stored values
def test_a_stored_value_comes_back_and_none_removes_it(conn):
    pending.kv_set(conn, "consolidation_report", "three things from last night")
    assert pending.kv_get(conn, "consolidation_report") == "three things from last night"
    pending.kv_set(conn, "consolidation_report", None)
    assert pending.kv_get(conn, "consolidation_report") is None
    with conn:
        conn.execute("INSERT INTO kv(key, value) VALUES ('broken', '{not json')")
    assert pending.kv_get(conn, "broken") is None


# ------------------------------------------------------------------ weekly and monthly work
SUNDAY = dt.date(2026, 11, 29)


def test_a_weekly_job_runs_once_a_week_and_is_made_up_after_a_missed_sunday(conn):
    periodic = Periodic(conn)
    assert Periodic.last_weekday(6, SUNDAY) == SUNDAY
    assert Periodic.last_weekday(6, SUNDAY + dt.timedelta(days=3)) == SUNDAY
    periodic.done("weekly-reflection", SUNDAY - dt.timedelta(days=7))     # last week's run
    # Sunday itself: owed. The PC slept: still owed on Monday and Tuesday.
    for day in (0, 1, 2):
        today = SUNDAY + dt.timedelta(days=day)
        assert periodic.due("weekly-reflection", Periodic.last_weekday(6, today)), day
    periodic.done("weekly-reflection", SUNDAY + dt.timedelta(days=2))     # made up on Tuesday
    for day in (2, 3, 6):
        today = SUNDAY + dt.timedelta(days=day)
        assert not periodic.due("weekly-reflection", Periodic.last_weekday(6, today)), day
    next_sunday = SUNDAY + dt.timedelta(days=7)
    assert periodic.due("weekly-reflection", Periodic.last_weekday(6, next_sunday))


def test_a_monthly_job_is_made_up_after_a_missed_first_of_the_month(conn):
    periodic = Periodic(conn)
    periodic.done("monthly-hindsight", dt.date(2026, 11, 1))
    assert not periodic.due("monthly-hindsight", Periodic.first_of_month(dt.date(2026, 11, 30)))
    for day in (1, 2, 9):                                   # asleep on the 1st: owed until done
        assert periodic.due("monthly-hindsight", Periodic.first_of_month(dt.date(2026, 12, day)))
    periodic.done("monthly-hindsight", dt.date(2026, 12, 2))
    assert not periodic.due("monthly-hindsight", Periodic.first_of_month(dt.date(2026, 12, 20)))


def test_the_first_day_with_no_mark_starts_the_count_and_makes_nothing_up(conn):
    periodic = Periodic(conn)
    today = dt.date(2026, 12, 2)
    assert periodic.first_time("monthly-hindsight", today) is True       # caller skips
    assert periodic.first_time("monthly-hindsight", today) is False
    assert not periodic.due("monthly-hindsight", Periodic.first_of_month(today))
    assert periodic.due("monthly-hindsight", Periodic.first_of_month(dt.date(2027, 1, 1)))


# ------------------------------------------------------------------ Telegram
def _interface():
    return telegram_io.TelegramInterface(CompanionConfig(), asyncio.Event(), on_message=None)


def test_an_unknown_command_gets_an_answer_instead_of_silence():
    iface = _interface()
    replies: list[str] = []

    async def reply_text(text: str) -> None:
        replies.append(text)

    update = SimpleNamespace(message=SimpleNamespace(text="/stauts now", reply_text=reply_text))
    asyncio.run(iface._on_unknown_command(update, None))
    assert len(replies) == 1 and "/stauts" in replies[0] and "/help" in replies[0]


def test_the_waiting_messages_are_reported_whenever_they_change(monkeypatch):
    seen: list[list[str]] = []
    answered: list[str] = []

    async def on_message(text: str) -> str:
        answered.append(text)
        return "ok"

    async def scenario():
        iface = telegram_io.TelegramInterface(CompanionConfig(), asyncio.Event(), on_message)
        iface.on_inbox_change = seen.append
        monkeypatch.setattr(telegram_io, "COALESCE_SECONDS", 0.01)

        async def nothing(*a, **k):
            return SimpleNamespace(message_id=1)

        iface.app = SimpleNamespace(bot=SimpleNamespace(send_chat_action=nothing,
                                                        send_message=nothing))
        monkeypatch.setattr(iface, "send_chunked", nothing)
        iface._queue(1, "first message")
        iface._queue(1, "second message")
        await iface._drainer

    asyncio.run(scenario())
    assert seen[:2] == [["first message"], ["first message", "second message"]]
    assert seen[-1] == [], "taken by the brain: nothing waits any more"
    assert len(answered) == 1 and "first message" in answered[0] and "second message" in answered[0]


def test_a_fault_in_the_bookkeeping_never_stops_a_message():
    iface = _interface()
    iface.on_inbox_change = lambda waiting: 1 / 0
    iface._inbox.append("a message")
    iface._inbox_changed()                                  # must not raise
