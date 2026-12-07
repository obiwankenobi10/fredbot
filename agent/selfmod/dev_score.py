"""What Fred shipped versus what it only wrote down, for /status.

WHY: on 2026-11-08 the owner found a week of "self-change" commits that were all GOALS.md
edits. Note-keeping is necessary, but it is not development, and a log that counts both
the same way hides the difference. This line keeps them apart.
"""
from __future__ import annotations

import sqlite3
import subprocess
import time

from agent.common import paths
from agent.common.logging_setup import get_logger

LOG = get_logger("companion.devscore", "agent.log")

CREATE_NO_WINDOW = 0x08000000


def _count(conn: sqlite3.Connection, sql: str, since: float) -> int:
    return int(conn.execute(sql, (since,)).fetchone()[0] or 0)


_NOTE_EDITS: dict[int, tuple[float, str]] = {}      # days -> (when counted, the count)
NOTE_EDITS_KEEP = 600                               # seconds a count is reused


def _note_edits(days: int) -> str:
    """Class-A self-change commits (GOALS, persona, user model) in the companion repo.
    Counted with git, which runs on the main loop (/status), so a count is kept for ten
    minutes."""
    kept = _NOTE_EDITS.get(days)
    if kept and time.time() - kept[0] < NOTE_EDITS_KEEP:
        return kept[1]
    answer = _count_note_edits(days)
    _NOTE_EDITS[days] = (time.time(), answer)
    return answer


def _count_note_edits(days: int) -> str:
    try:
        out = subprocess.run(["git", "log", f"--since={days} days ago", "--format=%s"],
                             cwd=str(paths.HOME), capture_output=True, text=True,
                             encoding="utf-8", errors="replace",
                             creationflags=CREATE_NO_WINDOW, timeout=10)
    except (OSError, subprocess.TimeoutExpired):
        return "?"
    return str(sum(line.startswith("self-change(class=A)") for line in out.stdout.splitlines()))


def _reports(since: float) -> int:
    try:
        # Proposals' diffs and the daily critiques are bookkeeping, not research output.
        return sum(1 for p in paths.REPORTS_DIR.rglob("*.md")
                   if not {"code_changes", "critiques"} & set(p.parts)
                   and p.stat().st_mtime >= since)
    except OSError:
        return 0


def summary(conn: sqlite3.Connection, days: int = 7) -> str:
    """Two lines: shipped work, then note-keeping, over the last `days` days."""
    since = time.time() - days * 86400
    try:
        merged = _count(conn, "SELECT COUNT(*) FROM events WHERE ts >= ? AND "
                              "tags LIKE '%code-change%' AND content LIKE 'Code change merged%'",
                        since)
        proposed = _count(conn, "SELECT COUNT(*) FROM approvals WHERE ts >= ? AND "
                                "action_kind = 'code_change'", since)
        refused = _count(conn, "SELECT COUNT(*) FROM approvals WHERE ts >= ? AND "
                               "action_kind = 'code_change' AND status = 'denied'", since)
        skills = _count(conn, "SELECT COUNT(*) FROM events WHERE ts >= ? AND "
                              "content LIKE 'Skill activated:%'", since)
        decided = _count(conn, "SELECT COUNT(*) FROM events WHERE ts >= ? AND "
                               "tags LIKE '%queue-decision%'", since)
        filed = _count(conn, "SELECT COUNT(*) FROM events WHERE ts >= ? AND "
                             "tags = 'discovery,queue'", since)
    except sqlite3.Error as e:
        LOG.warning("development summary unavailable: %s", e)
        return "development: unavailable"
    return (f"development {days}d: {merged} code changes merged ({proposed} proposed, "
            f"{refused} refused) · {skills} skills activated · {_reports(since)} reports · "
            f"queue {decided} decided / {filed} filed\n"
            f"note-keeping {days}d: {_note_edits(days)} GOALS/persona/user-model edits")
