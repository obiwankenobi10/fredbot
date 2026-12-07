"""Wakings Fred schedules for himself: which may wait, and what he is told about it.

WHY (2026-12-02): twice in two days Fred promised the owner a fix "in 20 minutes" and nothing
happened. The first waking was refused by the daily count when it came due. The second was
never scheduled, because one was already waiting. Both times the tool had answered
"scheduled", and nobody was told. A waiting waking also lived only in memory, so any restart
(a merged code change, a reboot) dropped it.

So this module answers truthfully, keeps what waits in the database, and treats a waking
scheduled inside a chat with the owner as a promise to him: own slots, not user-facing (it runs
in quiet hours), and the caller runs it outside the budgets that bound Fred's own curiosity.
A promise cannot loop: only a chat the owner started can create one.
"""
from __future__ import annotations

import json
import math
import sqlite3
import time
from collections.abc import Awaitable, Callable
from typing import Any

from agent.common.logging_setup import get_logger
from agent.core import taint
from agent.scheduler import Scheduler

LOG = get_logger("companion.wakeups", "agent.log")

KV_KEY = "waiting_wakeups"
OWN_SLOT = "self-wakeup"       # one waking of his own may wait
PROMISE_SLOTS = 3              # follow-ups promised to the owner that may wait at one time
NOT = "NOT scheduled"          # every refusal starts with this (the tool checks for it)
MAX_DELAY_SECONDS = 30 * 86400  # further away than this is a mistake (a timestamp, infinity)

Runner = Callable[[dict[str, Any]], Awaitable[None]]


class Wakeups:
    """Schedules one-shot wakings and remembers them across restarts.

    Args:
        scheduler: Fred's scheduler (its one-shot jobs carry the waiting wakings).
        conn: The companion database (table kv).
        run: Called when a waking comes due, with its record: due, note, promised,
            after_reading.
    """

    def __init__(self, scheduler: Scheduler, conn: sqlite3.Connection, run: Runner) -> None:
        self.scheduler = scheduler
        self.conn = conn
        self.run = run
        self.waiting: dict[str, dict[str, Any]] = {}       # job name -> record

    def _save(self) -> None:
        value = json.dumps(list(self.waiting.values()))
        with self.conn:
            self.conn.execute(
                "INSERT INTO kv(key,value) VALUES(?,?) ON CONFLICT(key) DO UPDATE SET value=?",
                (KV_KEY, value, value))

    def plan(self, delay_seconds: float, note: str, *, promised: bool,
             after_reading: bool = False, private: bool = False) -> str:
        """Schedule one waking. Returns what happened, in words for Fred.

        Args:
            delay_seconds: From now; at least a minute.
            note: What the waking is for, in Fred's words.
            promised: True when it was scheduled inside a chat with the owner.
            after_reading: True when the scheduling waking had read outside content.
            private: True when it had read a file from outside the two project roots: the
                note may hold what the file said, so the waking it starts carries the
                same mark (taint.PRIVATE) and cannot send it out either.

        Returns:
            "scheduled in N minutes", or a sentence starting with NOT that says what is
            in the way.
        """
        try:
            delay = float(delay_seconds)
        except (TypeError, ValueError):
            delay = math.nan
        if not math.isfinite(delay) or delay > MAX_DELAY_SECONDS:
            # A slot taken by a waking that never comes due would be lost for good.
            return (f"{NOT}: the delay must be a number of minutes, 30 days at most. Say "
                    "plainly that it is not scheduled. Never tell the owner it is.")
        delay = max(60.0, delay)
        record = {"due": time.time() + delay, "note": note, "promised": promised,
                  "after_reading": after_reading, "private": private}
        name = self._place(record, delay)
        if name is not None:
            try:
                self._save()
            except sqlite3.Error:
                LOG.exception("a waiting wakeup could not be saved")
                self.waiting.pop(name, None)
                self.scheduler.cancel_once(name)
                return (f"{NOT}: it could not be saved, so a restart would lose it. Do this "
                        "work now, in this waking, or say plainly that it is not scheduled. "
                        "Never tell the owner it is.")
            return f"scheduled in {delay / 60:.0f} minutes"
        slots = self._slots(promised)
        # A note written after private reading is quoted with its label: the answer of the
        # tool then sets the mark on the waking that is shown it (core/result_hooks.py).
        waiting = "; ".join(
            f"{time.strftime('%H:%M', time.localtime(w['due']))} "
            f"{taint.PRIVATE_PREFIX if w.get('private') else ''}{w['note'][:80]}"
            for w in sorted(self.waiting.values(), key=lambda w: w["due"])
            if w["promised"] == promised)
        LOG.info("wakeup not scheduled: %d already waiting (promised=%s)", len(slots), promised)
        return (f"{NOT}: "
                + (f"{PROMISE_SLOTS} follow-ups you promised the owner are" if promised
                   else "a waking of yours is")
                + f" already waiting ({waiting}). Do this work now, in this waking, or say "
                "plainly that it is not scheduled. Never tell the owner it is.")

    @staticmethod
    def _slots(promised: bool) -> list[str]:
        return [f"promise-{i}" for i in range(1, PROMISE_SLOTS + 1)] if promised else [OWN_SLOT]

    def _place(self, record: dict[str, Any], delay: float) -> str | None:
        """Give the record a free slot and a job. Returns the slot, or None when all are
        taken. Does not save."""
        for name in self._slots(bool(record["promised"])):
            if name in self.waiting:
                # The scheduler takes a due job off its list one step before the job runs.
                # In that step the slot looks free there while its record is still here; a
                # new waking put in it would be wiped when the old one starts.
                continue
            if self.scheduler.schedule_once(name, delay, self._runner(name, record),
                                            user_facing=not record["promised"],
                                            promised=bool(record["promised"])):
                self.waiting[name] = record
                return name
        return None

    def _runner(self, name: str, record: dict[str, Any]) -> Callable[[], Awaitable[None]]:
        async def due() -> None:
            if self.waiting.get(name) is record:   # before the run: a crash must not repeat it
                del self.waiting[name]
                self._save()
            await self.run(record)
        return due

    def restore(self) -> int:
        """At boot: schedule again what was waiting when the last process stopped. One
        that came due meanwhile runs a minute from now. Returns how many were restored."""
        row = self.conn.execute("SELECT value FROM kv WHERE key=?", (KV_KEY,)).fetchone()
        try:
            kept = json.loads(row[0]) if row and row[0] else []
        except (ValueError, TypeError):
            kept = []
        for w in kept if isinstance(kept, list) else []:
            try:
                delay = float(w["due"]) - time.time()
                if not math.isfinite(delay):
                    raise ValueError("no usable time")
                delay = min(max(60.0, delay), MAX_DELAY_SECONDS)
                record = {"due": time.time() + delay, "note": str(w["note"]),
                          "promised": bool(w.get("promised")),
                          "after_reading": bool(w.get("after_reading")),
                          "private": bool(w.get("private"))}
                if self._place(record, delay) is None:
                    LOG.warning("a waiting wakeup found no free slot at boot: %r", w)
            except (KeyError, TypeError, ValueError, AttributeError):
                LOG.warning("a waiting wakeup could not be restored: %r", w)
        self._save()        # once, after all are placed: a stop half-way must lose none
        if self.waiting:
            LOG.info("restored %d waiting wakeup(s) after the restart", len(self.waiting))
        return len(self.waiting)
