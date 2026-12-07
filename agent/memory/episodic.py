"""Episodic memory: the append-only journal of the companion's life.

Every exchange, action, approval, and outcome lands here with a provenance tag.
Retrieval is FTS5 (BM25) with a recency tiebreak, hard-capped to a token budget so
context assembly stays predictable (token-efficiency invariant 13c).
"""
from __future__ import annotations

import re
import sqlite3
import time
from dataclasses import dataclass

from agent.common.logging_setup import get_logger
from agent.memory import db as db_mod

LOG = get_logger("companion.episodic", "agent.log")

RETRIEVAL_CHAR_BUDGET = 8000  # ~2k tokens
_WORD_RE = re.compile(r"[A-Za-z0-9_çğıöşüÇĞİÖŞÜ]{3,}")


@dataclass
class Event:
    id: int
    ts: float
    kind: str
    content: str
    provenance: str
    tags: str


@dataclass
class Turn:
    """One chat message between the owner and Fred, in full."""
    ts: float
    role: str      # owner | fred
    text: str
    private: bool = False   # written by a waking that held a file from outside the roots


CONVERSATION_KEEP_DAYS = 90


class Journal:
    """Synchronous, short-transaction journal on the shared companion DB."""

    def __init__(self, conn: sqlite3.Connection | None = None) -> None:
        self.conn = conn or db_mod.connect()

    # -- the conversation, in full ----------------------------------------------
    def record_turn(self, role: str, text: str, private: bool = False) -> None:
        """Keep one chat message in full (role: owner | fred). private: the waking that
        wrote it held a file from outside the project roots; the conversation window then
        shows the message with the label, and the chat that sees it starts with the mark."""
        if role not in ("owner", "fred") or not text.strip():
            return
        with self.conn:
            self.conn.execute("INSERT INTO conversation(ts, role, text, private) "
                              "VALUES (?,?,?,?)", (time.time(), role, text, int(bool(private))))

    def recent_turns(self, hours: float = 72, limit: int = 8) -> list[Turn]:
        """The latest chat messages, oldest first."""
        rows = self.conn.execute(
            "SELECT ts, role, text, private FROM conversation WHERE ts > ? "
            "ORDER BY ts DESC, id DESC LIMIT ?", (time.time() - hours * 3600, limit)).fetchall()
        return [Turn(r["ts"], r["role"], r["text"], bool(r["private"])) for r in reversed(rows)]

    def prune_conversation(self, keep_days: int = CONVERSATION_KEEP_DAYS) -> int:
        """Drop chat messages older than `keep_days` (hourly housekeeping calls this)."""
        with self.conn:
            cur = self.conn.execute("DELETE FROM conversation WHERE ts < ?",
                                    (time.time() - keep_days * 86400,))
        return cur.rowcount

    def record(self, kind: str, content: str, *, provenance: str = "system",
               tags: str = "", private: bool | None = None) -> int:
        """Append one event; returns its id. Content is stored verbatim (scrub upstream).

        private: the text comes from a waking that held a file from outside the project
        roots. None = ask the mark of the waking that is running now (right for a tool
        that records while it runs; Brain clears the mark when a waking ends). Code that
        stores a waking's text after it ended passes taint.held(result). Such an entry
        starts with taint.PRIVATE_PREFIX: the label travels in the text.
        """
        from agent.core import taint
        if private is None:
            private = taint.private()
        if private and taint.PRIVATE_LABEL not in content[:80]:
            content = taint.PRIVATE_PREFIX + content
        with self.conn:
            cur = self.conn.execute(
                "INSERT INTO events(ts, kind, content, provenance, tags) VALUES (?,?,?,?,?)",
                (time.time(), kind, content, provenance, tags))
        return int(cur.lastrowid)

    def record_waking(self, purpose: str, ok: bool, cost_usd: float | None,
                      input_tokens: int, output_tokens: int, denied: int,
                      error: str | None = None, turns: int = 0,
                      user_initiated: bool | None = None) -> None:
        """One row per waking. user_initiated: the owner started it (Brain says so on the
        result); None = decide from the purpose name, for the callers that record a
        waking without its result at hand."""
        started_by_owner = bool(user_initiated) or purpose in db_mod.USER_INITIATED_PURPOSES
        with self.conn:
            self.conn.execute(
                "INSERT INTO wakings(ts, purpose, ok, cost_usd, input_tokens, output_tokens, "
                "denied_tools, error, turns, user_initiated) VALUES (?,?,?,?,?,?,?,?,?,?)",
                (time.time(), purpose, int(ok), cost_usd, input_tokens, output_tokens,
                 denied, error, turns, int(started_by_owner)))
        if purpose != "review":      # the second reader's call happens INSIDE a waking
            # Every waking is recorded here when it ends: the one place where code can say
            # how the skills it opened did (selfmod/skills.grade_uses).
            try:
                from agent.selfmod import skills
                skills.grade_uses(self.conn, ok, denied)
            except Exception:  # noqa: BLE001 - grading must never break the ledger
                LOG.warning("skill uses could not be graded", exc_info=True)

    def search(self, query: str, limit: int = 8) -> list[Event]:
        """BM25 search; falls back to recency when the query yields no FTS terms."""
        terms = _WORD_RE.findall(query)[:8]
        if not terms:
            return self.recent(hours=48, limit=limit)
        fts_query = " OR ".join(f'"{t}"' for t in terms)
        try:
            rows = self.conn.execute(
                "SELECT e.* FROM events_fts f JOIN events e ON e.id = f.rowid "
                "WHERE events_fts MATCH ? ORDER BY bm25(events_fts), e.ts DESC LIMIT ?",
                (fts_query, limit)).fetchall()
        except sqlite3.OperationalError as e:
            LOG.warning("FTS query failed (%s) — falling back to recency", e)
            return self.recent(hours=48, limit=limit)
        return [Event(**dict(r)) for r in rows]

    def recent(self, hours: float = 24, kinds: tuple[str, ...] | None = None,
               limit: int = 20) -> list[Event]:
        sql = "SELECT * FROM events WHERE ts > ?"
        args: list = [time.time() - hours * 3600]
        if kinds:
            sql += f" AND kind IN ({','.join('?' * len(kinds))})"
            args += list(kinds)
        sql += " ORDER BY ts DESC LIMIT ?"
        args.append(limit)
        rows = self.conn.execute(sql, args).fetchall()
        return [Event(**dict(r)) for r in rows]

    def retrieval_snippet(self, query: str, *, skip_exchanges_since: float | None = None) -> str:
        """Budgeted context block for a waking: relevant events, newest first.

        skip_exchanges_since: leave out chat exchanges from that time on, because the caller
        already shows them in full (the recent-conversation window).
        """
        events = self.search(query, limit=12)
        parts: list[str] = []
        used = 0
        for ev in events:
            if (skip_exchanges_since is not None and ev.kind == "exchange"
                    and ev.ts >= skip_exchanges_since):
                continue
            line = (f"[{time.strftime('%Y-%m-%d %H:%M', time.localtime(ev.ts))} "
                    f"{ev.kind}|{ev.provenance}] {ev.content}")
            if used + len(line) > RETRIEVAL_CHAR_BUDGET:
                break
            parts.append(line)
            used += len(line)
        return "\n".join(parts)

    @staticmethod
    def _local_midnight(days_back: int = 0) -> float:
        """The start of today (or of an earlier day) on this PC's clock."""
        import datetime as dt
        day = dt.date.today() - dt.timedelta(days=days_back)
        return dt.datetime.combine(day, dt.time.min).timestamp()

    def _tokens_between(self, start: float, end: float) -> tuple[int, float]:
        row = self.conn.execute(
            "SELECT COALESCE(SUM(input_tokens+output_tokens),0) AS t, "
            "COALESCE(SUM(cost_usd),0) AS c FROM wakings WHERE ts >= ? AND ts < ?",
            (start, end)).fetchone()
        return int(row["t"]), float(row["c"])

    def tokens_today(self) -> tuple[int, float]:
        """(total tokens, total cost) of today's wakings, for /status. Today starts at
        midnight on this PC's clock (until 2026-12-02: at midnight UTC)."""
        return self._tokens_between(self._local_midnight(), time.time() + 1)

    def tokens_yesterday(self) -> tuple[int, float]:
        """(total tokens, total cost) of the whole previous day, for the morning brief.
        The brief used to print today's first hours under the word "yesterday"."""
        return self._tokens_between(self._local_midnight(1), self._local_midnight())
