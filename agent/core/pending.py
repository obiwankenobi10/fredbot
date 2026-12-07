"""Work that waits, kept in the database so a restart or a sleeping PC loses none of it.

WHY (Gemini review 2026-12-02, C-10 and C-13, design CD-02): what Fred had planned lived
in four different places, and three of them were memory. A promised waking was already
kept (agent/core/wakeups.py). The rest died with every restart, and Fred restarts each
time an approved code change lands:

- the next READING session of a book (ReadingPlan);
- the servers he asked for, to be attached at his next waking (CapabilityRequests);
- last night's consolidation report, for the morning brief (a kv value, see runtime);
- and the weekly reflection, the monthly hindsight and the Sunday work review ran only
  if the PC was awake at their minute on their day (Periodic): asleep on Sunday at 04:30
  meant no reflection that week, with no line in any log.

Everything here is small on purpose: each class holds one kind of waiting work, takes
the database connection it stores to, and can be run in a test without the daemon.
"""
from __future__ import annotations

import datetime as dt
import json
import sqlite3
import time
from collections.abc import Awaitable, Callable
from typing import Any

from agent.common.logging_setup import get_logger

LOG = get_logger("companion.pending", "agent.log")


def kv_get(conn: sqlite3.Connection, key: str) -> Any:
    """A stored JSON value, or None when there is none or it cannot be read."""
    row = conn.execute("SELECT value FROM kv WHERE key=?", (key,)).fetchone()
    if row is None or row[0] is None:
        return None
    try:
        return json.loads(row[0])
    except (TypeError, ValueError):
        return None


def kv_set(conn: sqlite3.Connection, key: str, value: Any) -> None:
    """Store a JSON value; None removes it."""
    with conn:
        if value is None:
            conn.execute("DELETE FROM kv WHERE key=?", (key,))
        else:
            text = json.dumps(value)
            conn.execute(
                "INSERT INTO kv(key,value) VALUES(?,?) ON CONFLICT(key) DO UPDATE SET value=?",
                (key, text, text))


# ------------------------------------------------------------------ requested servers
class CapabilityRequests:
    """Servers Fred asked for; attached at his next waking, then cleared. Kept across a
    restart (a request made just before one used to be forgotten)."""

    KEY = "capability_requests"

    def __init__(self, conn: sqlite3.Connection | None = None) -> None:
        self.conn = conn
        stored = kv_get(conn, self.KEY) if conn is not None else None
        self._pending: list[str] = [s for s in stored or [] if isinstance(s, str)][:10]

    def _save(self) -> None:
        if self.conn is not None:
            try:
                kv_set(self.conn, self.KEY, self._pending or None)
            except sqlite3.Error:
                LOG.warning("requested servers could not be saved", exc_info=True)

    def add(self, server: str, why: str) -> None:
        if server not in self._pending:
            self._pending.append(server)
            self._save()
        LOG.info("capability requested: %s (%s)", server, why[:80])

    def pop_all(self) -> list[str]:
        out, self._pending = self._pending, []
        if out:
            self._save()
        return out


# ------------------------------------------------------------------ reading sessions
ReadingRunner = Callable[[str, str, bool], Awaitable[bool | None]]


class ReadingPlan:
    """The next reading session of a book, and whether reading has stalled.

    Args:
        scheduler: Fred's scheduler (its one-shot job "reading" carries the session).
        conn: The companion database (table kv).
        run: Called when the session comes due, with (book, note, private). It returns
            True when a page was read, False when none was, None when the session did
            not run at all (no energy, no book reader).
        min_minutes: The shortest wait between two sessions.
        idle_limit: Sessions in a row that read no page before reading stops itself.
        stall_seconds: How long it then stays stopped.
    """

    KEY = "reading_pending"
    STATE_KEY = "reading_state"
    SLOT = "reading"

    def __init__(self, scheduler: Any, conn: sqlite3.Connection, run: ReadingRunner, *,
                 min_minutes: float = 2.0, idle_limit: int = 3,
                 stall_seconds: float = 6 * 3600,
                 on_stall: Callable[[str, bool], None] | None = None) -> None:
        self.scheduler, self.conn, self.run = scheduler, conn, run
        self.on_stall = on_stall       # told the book (and its mark) when reading stops itself
        self.min_minutes, self.idle_limit, self.stall_seconds = min_minutes, idle_limit, stall_seconds
        state = kv_get(conn, self.STATE_KEY) or {}
        self.idle = int(state.get("idle", 0) or 0)
        self.stalled_until = float(state.get("stalled_until", 0.0) or 0.0)

    def _save_state(self) -> None:
        kv_set(self.conn, self.STATE_KEY, {"idle": self.idle, "stalled_until": self.stalled_until})

    def stalled(self) -> bool:
        return time.time() < self.stalled_until

    def plan(self, minutes: float, book: str, note: str, private: bool = False) -> str:
        """Schedule one session. Returns '' when it is scheduled, else why not."""
        delay = max(self.min_minutes, float(minutes)) * 60
        record = {"due": time.time() + delay, "book": book, "note": note, "private": bool(private)}
        if not self._place(record, delay):
            return ("a reading session is already scheduled; it will run first. Schedule "
                    "the next one from inside it")
        try:
            kv_set(self.conn, self.KEY, record)
        except sqlite3.Error:
            LOG.exception("a reading session could not be saved")
            self.scheduler.cancel_once(self.SLOT)
            return "it could not be saved, so a restart would lose it; try again"
        return ""

    def _place(self, record: dict[str, Any], delay: float) -> bool:
        async def due() -> None:
            # Taken off the waiting list only if it is still THIS session (the session may
            # schedule the next one while it runs, into the same place).
            if kv_get(self.conn, self.KEY) == record:
                kv_set(self.conn, self.KEY, None)
            if self.stalled():
                return
            read = await self.run(str(record["book"]), str(record["note"]),
                                  bool(record.get("private")))
            if read is None:
                return
            self.idle = 0 if read else self.idle + 1
            if self.idle >= self.idle_limit:
                # Three sessions that read no page are a fault, not reading.
                self.idle, self.stalled_until = 0, time.time() + self.stall_seconds
                self.scheduler.cancel_once(self.SLOT)
                kv_set(self.conn, self.KEY, None)
                if self.on_stall is not None:
                    self.on_stall(str(record["book"]), bool(record.get("private")))
            self._save_state()

        return self.scheduler.schedule_once(self.SLOT, delay, due, user_facing=False)

    def restore(self) -> bool:
        """At boot: put the session that was waiting back. True when there was one."""
        record = kv_get(self.conn, self.KEY)
        if not isinstance(record, dict) or not record.get("book"):
            return False
        try:
            delay = max(60.0, float(record["due"]) - time.time())
        except (KeyError, TypeError, ValueError):
            delay = 60.0
        placed = self._place(record, delay)
        if placed:
            LOG.info("restored the waiting reading session after the restart: %s",
                     str(record["book"])[:80])
        return placed


# ------------------------------------------------------------------ weekly and monthly work
class Periodic:
    """Has this week's (or this month's) run of a job happened yet?

    A job that belongs to a day (Sunday, the first of the month) is asked EVERY day
    whether its last run is older than the latest such day. So a day the PC slept
    through is made up on the next one, instead of being skipped for a week or a month.
    """

    PREFIX = "periodic:"

    def __init__(self, conn: sqlite3.Connection) -> None:
        self.conn = conn

    def _last(self, key: str) -> dt.date | None:
        value = kv_get(self.conn, self.PREFIX + key)
        try:
            return dt.date.fromisoformat(str(value)) if value else None
        except ValueError:
            return None

    @staticmethod
    def last_weekday(weekday: int, today: dt.date | None = None) -> dt.date:
        """The latest day with this weekday (Monday = 0), today included."""
        today = today or dt.date.today()
        return today - dt.timedelta(days=(today.weekday() - weekday) % 7)

    @staticmethod
    def first_of_month(today: dt.date | None = None) -> dt.date:
        return (today or dt.date.today()).replace(day=1)

    def due(self, key: str, anchor: dt.date) -> bool:
        """True when the job has not run on or after `anchor`."""
        last = self._last(key)
        return last is None or last < anchor

    def first_time(self, key: str, today: dt.date | None = None) -> bool:
        """True when the job has no mark at all: then today counts as its start, so a
        monthly job does not fire in the middle of the month it was first switched on."""
        if self._last(key) is not None:
            return False
        self.done(key, (today or dt.date.today()) - dt.timedelta(days=0))
        return True

    def done(self, key: str, today: dt.date | None = None) -> None:
        kv_set(self.conn, self.PREFIX + key, (today or dt.date.today()).isoformat())
