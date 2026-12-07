"""Offline tests: the weekly reflection reads this week, not its own summary of the last.

The bug (reported by Fred on 2026-10-11, 10-19 and 11-08, the last word for word): the
digest was "every reflection and outcome event of the last 7 days". The reflection runs on
Sunday at 04:30 and stores its own summary about a minute later, so that summary was always
seven days minus a minute old, inside the window, printed first and without a date. In a
quiet week it was the whole "journal".
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pytest

from agent.memory import db as db_mod
from agent.memory.episodic import Journal
from agent.selfmod import reflection

WEEK = 7 * 86400


@pytest.fixture()
def journal(tmp_path):
    conn = db_mod.connect(tmp_path / "t.sqlite")
    yield Journal(conn)
    conn.close()


def event(journal, ago: float, kind: str, content: str, tags: str, now: float) -> None:
    with journal.conn:
        journal.conn.execute("INSERT INTO events(ts, kind, content, provenance, tags) "
                             "VALUES (?,?,?,?,?)", (now - ago, kind, content, "system", tags))


def last_run(journal, ago: float, now: float, ok: int = 1) -> None:
    with journal.conn:
        journal.conn.execute("INSERT INTO wakings(ts, purpose, ok) VALUES (?,?,?)",
                             (now - ago, "weekly-reflection", ok))


def test_last_weeks_own_summary_is_not_this_weeks_news(journal):
    now = time.time()
    # last Sunday: the run was logged at 04:32:03 and its summary a moment before
    last_run(journal, WEEK - 123, now)
    event(journal, WEEK - 120, "reflection", "Weekly reflection: explore wakings failed 71%, "
          "47 of 66 runs", "weekly", now)
    event(journal, WEEK - 6 * 3600, "outcome", "Work review: the owner shipped the ledger",
          "work-review", now)
    dump, previous, since = reflection.weekly_digest(journal, now)
    assert "nothing was recorded" in dump, "a quiet week says so"
    assert "71%" not in dump and "Work review" not in dump
    assert "explore wakings failed 71%" in previous and previous.startswith("[")
    assert abs(since - (now - WEEK + 123)) < 1, "the window starts where the last run ended"


def test_this_weeks_events_are_dated_and_repeats_are_counted(journal):
    now = time.time()
    last_run(journal, WEEK, now)
    event(journal, WEEK + 3600, "reflection", "Waking 'chat' failed: older than the last run",
          "failure", now)
    event(journal, 5 * 86400, "reflection", "the owner refused my proposal ab12 (X post). He "
          "gave no reason.", "approval,denied", now)
    for days in (4, 3, 2):
        event(journal, days * 86400, "reflection", "Self-critique skipped: the waking ended "
              "without record_critique.", "self-critique,skipped", now)
    event(journal, 86400, "outcome", "Skill 'check-first' failed: made the answer longer",
          "skill,outcome", now)
    event(journal, 3600, "fact", "not a reflection", "fact", now)
    dump, _, _ = reflection.weekly_digest(journal, now)
    lines = dump.splitlines()
    assert len(lines) == 3 and all(line.startswith("- [") for line in lines)
    assert "the owner refused my proposal" in lines[0]
    assert "Self-critique skipped" in lines[1] and "(x3, last " in lines[1]
    assert "Skill 'check-first' failed" in lines[2]
    assert "older than the last run" not in dump and "not a reflection" not in dump


def test_the_first_run_and_a_long_gap_have_sane_windows(journal):
    now = time.time()
    event(journal, 6 * 86400, "reflection", "six days ago", "failure", now)
    event(journal, 8 * 86400, "reflection", "eight days ago", "failure", now)
    dump, previous, _ = reflection.weekly_digest(journal, now)
    assert "six days ago" in dump and "eight days ago" not in dump and previous == "(none yet)"
    last_run(journal, 40 * 86400, now)                 # Fred was off for weeks
    event(journal, 20 * 86400, "reflection", "twenty days ago", "failure", now)
    dump, _, since = reflection.weekly_digest(journal, now)
    assert "eight days ago" in dump and "twenty days ago" not in dump
    assert abs(since - (now - 14 * 86400)) < 1


def test_a_run_that_failed_does_not_close_its_week(journal):
    """Audit: a failed run moved the window on, so its week was never reflected on."""
    now = time.time()
    last_run(journal, 2 * WEEK, now)
    last_run(journal, WEEK, now, ok=0)                       # login was down that Sunday
    event(journal, 10 * 86400, "reflection", "ten days ago, never looked at", "failure", now)
    dump, _, since = reflection.weekly_digest(journal, now)
    assert "ten days ago, never looked at" in dump
    assert abs(since - (now - 2 * WEEK)) < 1


def test_noise_cannot_push_the_line_that_matters_out(journal):
    """Audit: the newest 80 rows were taken before own summaries were dropped and repeats
    merged, so 80 noisy rows hid an earlier refusal and the digest said 'nothing'."""
    now = time.time()
    last_run(journal, WEEK, now)
    event(journal, 6 * 86400, "reflection", "the owner refused my proposal ab12. His reason: "
          "too long.", "approval,denied", now)
    for n in range(120):
        event(journal, 5 * 86400 - n * 60, "reflection", "Waking 'explore' failed: login "
              "expired", "failure", now)
    for n in range(100):
        event(journal, 3600 + n, "outcome", f"Work review number {n}", "work-review", now)
    dump, _, _ = reflection.weekly_digest(journal, now)
    lines = dump.splitlines()
    assert len(lines) == 2 and "the owner refused my proposal ab12" in lines[0]
    assert "(x120, last " in lines[1]


def test_a_cut_digest_says_so(journal):
    now = time.time()
    last_run(journal, WEEK, now)
    for n in range(75):
        event(journal, 6 * 86400 - n * 600, "reflection", f"distinct failure number {n}",
              "failure", now)
    dump, _, _ = reflection.weekly_digest(journal, now)
    lines = dump.splitlines()
    assert lines[0] == "(15 older lines not shown)" and len(lines) == 61
    assert "distinct failure number 74" in lines[-1] and "number 14" not in dump


def test_the_prompt_says_what_period_it_covers():
    text = reflection.WEEKLY_PROMPT.format(journal_dump="D", stats="S", previous="P",
                                           since="Sun 15 Nov 04:32")
    assert "since your\nlast weekly reflection (Sun 15 Nov 04:32)" in text
    assert "NOT news about this week" in text and text.rstrip().endswith("P")
