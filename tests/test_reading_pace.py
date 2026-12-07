"""Reading sessions, run for real (they were tested by reading runtime.py's text until
2026-12-02, when the sessions moved into agent/core/reading.py and pending.ReadingPlan).

Design decision, 2026-11-29: reading the book is too slow. A reading session may book its follow-up
two minutes out (it only books one while there is more to read) and gets 30 steps, not 16.
The stop-itself rule (three sessions that read no page) and the one-at-a-time rule stay.
New on 2026-12-02 (Gemini review C-10): the session that waits survives a restart.
"""
from __future__ import annotations

import asyncio
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import pytest

from agent.common import paths
from agent.common.config import CompanionConfig
from agent.core import capabilities, reading, taint
from agent.core.brain import WakingResult
from agent.core.companion_tools import READING_TOOL_NAMES
from agent.core.drives import READING_PURPOSE
from agent.core.pending import ReadingPlan
from agent.memory import context, db as db_mod
from agent.memory.episodic import Journal
from agent.scheduler import Scheduler

TOOLS_SRC = (ROOT / "agent" / "core" / "companion_tools.py").read_text(encoding="utf-8")
PAGE = {reading.READ_PAGES: 9000}


@pytest.fixture()
def conn(tmp_path):
    c = db_mod.connect(tmp_path / "r.sqlite")
    yield c
    c.close()


def _job(scheduler: Scheduler, name: str = "once:reading"):
    return next(j for j in scheduler.jobs if j.name == name)


async def _fire(scheduler: Scheduler) -> None:
    """What the scheduler does when the one-shot job comes due."""
    job = _job(scheduler)
    scheduler.jobs.remove(job)
    await job.fn()


def _plan(conn, results: list, **kw) -> tuple[ReadingPlan, Scheduler, list]:
    ran: list[tuple[str, str, bool]] = []
    scheduler = Scheduler(CompanionConfig())

    async def run(book: str, note: str, private: bool):
        ran.append((book, note, private))
        return results.pop(0)

    return ReadingPlan(scheduler, conn, run, **kw), scheduler, ran


# ------------------------------------------------------------------ pacing and one at a time
def test_the_wait_between_reading_sessions_is_two_minutes(conn):
    assert reading.READING_MIN_MINUTES == 2.0
    plan, scheduler, _ran = _plan(conn, [], min_minutes=reading.READING_MIN_MINUTES)
    assert plan.plan(0.1, "A Book", "from page 1") == ""
    assert 115 <= _job(scheduler).next_due - time.time() <= 125
    # the tool must not raise it again to 20 before the plan sees it
    assert "minutes = max(2.0," in TOOLS_SRC
    assert "(2 or more)" in TOOLS_SRC and "(20 or more)" not in TOOLS_SRC


def test_one_reading_session_waits_at_a_time_and_it_may_run_in_quiet_hours(conn):
    plan, scheduler, _ran = _plan(conn, [])
    assert plan.plan(5, "A Book", "from page 1") == ""
    assert "already scheduled" in plan.plan(5, "Another", "x")
    assert _job(scheduler).user_facing is False


def test_a_session_books_the_next_one_from_inside_itself(conn):
    plan, scheduler, ran = _plan(conn, [True, True])

    async def run(book, note, private):
        ran.append((book, note, private))
        if len(ran) == 1:
            assert plan.plan(2, "A Book", "from page 41") == ""     # as the tool does
        return True

    plan.run = run
    plan.plan(2, "A Book", "from page 1")
    asyncio.run(_fire(scheduler))
    assert ran == [("A Book", "from page 1", False)]
    assert _job(scheduler) is not None, "the follow-up waits"
    asyncio.run(_fire(scheduler))
    assert [r[1] for r in ran] == ["from page 1", "from page 41"]


# ------------------------------------------------------------------ it stops itself
def test_three_sessions_that_read_no_page_stop_reading_for_a_while(conn):
    stopped: list[str] = []
    plan, scheduler, ran = _plan(conn, [False, False, False], idle_limit=3, stall_seconds=3600,
                                 on_stall=lambda book, private=False: stopped.append(book))
    for _ in range(3):
        assert plan.plan(2, "A Book", "page 1") == ""
        asyncio.run(_fire(scheduler))
    assert len(ran) == 3 and stopped == ["A Book"] and plan.stalled()
    again, _s, _r = _plan(conn, [])                      # and it stays stopped over a restart
    assert again.stalled()


def test_a_page_that_was_read_clears_the_count_and_a_session_that_did_not_run_counts_nothing(conn):
    plan, scheduler, _ran = _plan(conn, [False, None, False, True, False], idle_limit=3)
    for _ in range(5):
        plan.plan(2, "A Book", "page 1")
        asyncio.run(_fire(scheduler))
    assert not plan.stalled() and plan.idle == 1


# ------------------------------------------------------------------ it survives a restart
def test_the_waiting_session_is_put_back_after_a_restart(conn):
    plan, _scheduler, _ran = _plan(conn, [])
    assert plan.plan(30, "Pattern Recognition", "chapter 4, kernel methods", private=True) == ""
    after, scheduler, ran = _plan(conn, [True])          # a new process
    assert after.restore() is True
    assert 1700 <= _job(scheduler).next_due - time.time() <= 1810
    asyncio.run(_fire(scheduler))
    assert ran == [("Pattern Recognition", "chapter 4, kernel methods", True)]
    third, _s, _r = _plan(conn, [])
    assert third.restore() is False, "a session that ran does not come back"


def test_a_session_that_came_due_while_fred_was_down_runs_soon_after_boot(conn):
    plan, _scheduler, _ran = _plan(conn, [])
    plan.plan(2, "A Book", "page 1")
    with conn:
        conn.execute("UPDATE kv SET value=replace(value, '\"due\": ', '\"due\": -') "
                     "WHERE key='reading_pending'")
    after, scheduler, _r = _plan(conn, [True])
    assert after.restore() is True
    assert _job(scheduler).next_due - time.time() <= 61


# ------------------------------------------------------------------ the session itself
class Brain:
    def __init__(self, result: WakingResult) -> None:
        self.result, self.calls = result, []

    async def waking(self, prompt: str, **kw) -> WakingResult:
        self.calls.append({"prompt": prompt, **kw})
        return self.result


class Clock:
    def __init__(self, quiet: bool = False, budget: int = 2) -> None:
        self.quiet, self.budget, self.spent = quiet, budget, 0

    def in_quiet_hours(self) -> bool:
        return self.quiet

    def proactive_budget_left(self) -> int:
        return self.budget - self.spent

    def spend_proactive(self) -> None:
        self.spent += 1

    def try_spend_proactive(self) -> bool:
        if self.proactive_budget_left() <= 0:
            return False
        self.spent += 1
        return True


def _session(conn, monkeypatch, result: WakingResult, clock: Clock | None = None):
    monkeypatch.setattr(capabilities, "load_server_specs",
                        lambda: {reading.BOOK_SERVER: {"command": "x", "args": []}})
    monkeypatch.setattr(context, "build_system_prompt", lambda *a, **k: "system")
    sent: list[str] = []
    ledger: list[str] = []

    async def send(text: str) -> bool:
        sent.append(text)
        return True

    brain = Brain(result)
    session = reading.ReadingSession(brain, Journal(conn), CompanionConfig(), clock or Clock(),
                                     send, "companion-server", lambda p, r: ledger.append(p))
    return session, brain, sent, ledger


def test_a_reading_session_reaches_books_and_notes_and_nothing_else(conn, monkeypatch):
    for tool in ("write_file", "read_file", "remember", "schedule_reading"):
        assert f"mcp__companion__{tool}" in READING_TOOL_NAMES
    for tool in ("propose_change", "ask_to_use_tool", "request_capability", "schedule_wakeup",
                 "stage_code_change", "draft_skill", "queue_source",
                 "set_next_waking", "run_command", "github_read"):
        assert f"mcp__companion__{tool}" not in READING_TOOL_NAMES, tool
    assert not any("searxng" in t or "github" in t for t in READING_TOOL_NAMES)
    session, brain, _sent, ledger = _session(
        conn, monkeypatch, WakingResult(ok=True, text="QUIET", tool_chars=dict(PAGE)))
    assert asyncio.run(session.run("A Book", "from page 1")) is True
    call = brain.calls[0]
    assert call["purpose"] == READING_PURPOSE and ledger == [READING_PURPOSE]
    assert call["gate"].allowlist == READING_TOOL_NAMES
    assert call["gate"].read_only_servers == frozenset({"book-reader-mcp"})
    assert set(call["mcp_servers"]) == {"companion", "book-reader-mcp"}
    assert call["max_turns"] == 30 and call["result_chars"] == 32_000
    assert call["counted"] is False, "a reading session is outside the daily count"
    assert call["outside"] == ("a book and my note about it",)
    assert "40 to 80 pages" in call["prompt"] and "A Book" in call["prompt"]
    assert "schedule_reading for the next session" in call["prompt"]


def test_a_session_scheduled_after_private_reading_starts_with_that_mark(conn, monkeypatch):
    session, brain, _sent, _ledger = _session(
        conn, monkeypatch, WakingResult(ok=True, text="QUIET", tool_chars=dict(PAGE)))
    asyncio.run(session.run("A Book", "a note written after reading a file", private=True))
    assert taint.PRIVATE in brain.calls[0]["outside"]


def test_nothing_in_a_reading_session_costs_money_or_leaves_the_workspace(tmp_path, monkeypatch):
    """audit H5 and L4: book_convert could start paid page reading with a page count Fred
    chose, and notes could land in the folder the owner's sessions read as work to do."""
    out = reading.reading_convert({"file_path": "b.pdf", "force_ocr": True,
                                   "ocr_route": "gemini", "max_ocr_pages": 5000})
    assert out == {"file_path": "b.pdf", "force_ocr": False, "ocr_route": "none", "max_ocr_pages": 0}
    work, queue = tmp_path / "workspace", tmp_path / "queue"
    work.mkdir()
    queue.mkdir()
    monkeypatch.setattr(paths, "WRITABLE_ROOTS", (work, queue))
    monkeypatch.setattr(paths, "WORKSPACE_DIR", work)
    ok = {"path": str(work / "mcs" / "ch1.md"), "content": "x"}
    assert reading.reading_notes(dict(ok)) == ok
    assert "workspace only" in reading.reading_notes({"path": str(queue / "task.md"), "content": "x"})
    assert "refused" in reading.reading_notes({"path": str(tmp_path / "elsewhere.md")})
    assert set(reading.READING_RULES) == {"mcp__book-reader-mcp__book_convert",
                                          "mcp__companion__write_file"}


def test_a_page_counts_as_read_from_what_came_back_not_from_what_was_called(conn, monkeypatch):
    for chars, ok, expected in ((9000, True, True), (300, True, False), (0, True, False),
                                (9000, False, False)):
        session, _b, _s, _l = _session(conn, monkeypatch, WakingResult(
            ok=ok, text="QUIET", tool_chars={reading.READ_PAGES: chars},
            tools_used=["book_read_pages"]))
        assert asyncio.run(session.run("A Book", "p1")) is expected, (chars, ok)


def test_a_reply_that_ends_in_quiet_is_not_sent_and_a_real_one_follows_the_limits(conn, monkeypatch):
    for text in ("QUIET", "Saving my notes now.\nQUIET", ""):
        session, _b, sent, _l = _session(conn, monkeypatch,
                                         WakingResult(ok=True, text=text, tool_chars=dict(PAGE)))
        asyncio.run(session.run("A Book", "p1"))
        assert sent == []
    found = "Chapter 3 has a result you should see."
    session, _b, sent, _l = _session(conn, monkeypatch,
                                     WakingResult(ok=True, text=found, tool_chars=dict(PAGE)))
    asyncio.run(session.run("A Book", "p1"))
    assert sent == [found] and session.scheduler.spent == 1
    session, _b, sent, _l = _session(conn, monkeypatch, WakingResult(
        ok=True, text=found, tool_chars=dict(PAGE)), Clock(quiet=True))
    asyncio.run(session.run("A Book", "p1"))
    assert sent == []
    held = conn.execute("SELECT content FROM events WHERE tags='held,idea'").fetchall()
    assert held and found in held[-1]["content"]


def test_a_session_does_not_start_without_the_book_reader_or_without_energy(conn, monkeypatch):
    session, brain, _s, _l = _session(conn, monkeypatch, WakingResult(ok=True, text="QUIET"))
    monkeypatch.setattr(capabilities, "load_server_specs", lambda: {})
    assert asyncio.run(session.run("A Book", "p1")) is None and brain.calls == []
