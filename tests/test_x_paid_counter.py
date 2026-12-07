"""The paid X reader counts what it paid for (Gemini review P-01 and T-04, 2026-12-02).

The handle reader in senses/feeds.py ran in a worker thread and wrote the day's counter
from there, through the main loop's database connection. That raises. With paid reading
switched on, every run would have paid for its reads, failed before counting them, thrown
the posts away and paid again at the next run, never reaching the daily cap. It was off.
The guard written after 487 silent crashes of the same kind did not see it, because it
looked only at plain names handed to a thread, not at `self.method`.
"""
from __future__ import annotations

import ast
import asyncio
import sys
import threading
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pytest

from agent.common.config import CompanionConfig
from agent.memory import db as db_mod
from agent.memory.episodic import Journal
from agent.senses import x_reader
from agent.senses.feeds import FeedGatherer, FeedItem

import test_thread_affinity as guard


@pytest.fixture()
def journal(tmp_path):
    conn = db_mod.connect(tmp_path / "x.sqlite")
    yield Journal(conn)
    conn.close()


def _gatherer(journal: Journal, cap: int = 10) -> FeedGatherer:
    cfg = CompanionConfig(x_read_enabled=True, x_follow_handles=["someone"],
                          x_read_daily_cap=cap, arxiv_enabled=False,
                          github_feeds_enabled=False, web_feeds_enabled=False,
                          book_feeds_enabled=False)
    return FeedGatherer(cfg, journal)


def test_paid_reads_are_counted_and_kept_when_the_fetch_runs_in_a_thread(journal):
    g = _gatherer(journal)
    threads: list[int] = []
    budgets: list[int] = []

    def fetch(budget: int):
        threads.append(threading.get_ident())
        budgets.append(budget)
        return [FeedItem("x", f"p{len(budgets)}", "@someone: a post", "a post",
                         "https://x.com/someone/status/1", "someone", 0.5)], 4

    g._fetch_x = fetch
    assert asyncio.run(g.gather()) == 1
    assert threads and threads[0] != threading.get_ident()      # it really ran in a thread
    assert g._x_reads_today() == 4                               # and the reads are counted
    assert asyncio.run(g.gather()) == 1
    assert budgets == [10, 6] and g._x_reads_today() == 8        # the cap shrinks
    assert asyncio.run(g.gather()) == 1 and budgets[-1] == 2
    asyncio.run(g.gather())
    assert len(budgets) == 3 and g._x_reads_today() == 12        # cap reached: no fourth fetch


def test_both_paid_readers_spend_from_one_counter(journal):
    g = _gatherer(journal, cap=10)
    reader = x_reader.XReader(g.cfg, journal)
    g._add_x_reads(4)
    assert reader.reads_left() == 6
    reader._add_spend(3 * x_reader.POST_READ_COST)
    assert g._x_reads_today() == 7 and reader.reads_left() == 3


def test_the_real_fetcher_touches_no_database():
    """What made the fault: _fetch_x must hold no line that uses self.journal."""
    methods = {f.name: f for f in ast.walk(ast.parse(
        Path(sys.modules[FeedGatherer.__module__].__file__).read_text(encoding="utf-8")))
        if isinstance(f, (ast.FunctionDef, ast.AsyncFunctionDef))}
    assert not guard._touches_db(methods["_fetch_x"], methods, {"_fetch_x"})


def test_the_guard_now_sees_a_method_that_uses_the_database(tmp_path, monkeypatch):
    bad = tmp_path / "agent"
    bad.mkdir()
    (bad / "broken.py").write_text('''
import asyncio

class Gatherer:
    def _count(self, n):
        self.journal.conn.execute("UPDATE kv SET value=?", (n,))

    def _fetch(self, budget):
        self._count(budget)            # one call away from the database
        return []

    async def gather(self):
        return await asyncio.to_thread(self._fetch, 5)

    async def also(self):
        return await asyncio.to_thread(work, journal=self.journal)

    async def fine(self):
        return await asyncio.to_thread(self._pure, 5)

    def _pure(self, n):
        return n * 2
''', encoding="utf-8")
    monkeypatch.setattr(guard, "AGENT_DIR", bad)
    calls = {line: names for _f, line, names in guard._to_thread_calls()}
    flagged = [names for names in calls.values()
               if any(guard._shared(n) or "uses the database" in n for n in names)]
    assert len(calls) == 3 and len(flagged) == 2
    with pytest.raises(AssertionError, match="shared sqlite-backed object"):
        guard.test_no_to_thread_call_borrows_a_shared_journal()
