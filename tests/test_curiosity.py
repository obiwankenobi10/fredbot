"""Offline tests: curiosity engine — dedup, scoring, batch gating, budget caps."""
from __future__ import annotations

import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pytest

from agent.common.config import CompanionConfig
from agent.memory import db as db_mod
from agent.memory.episodic import Journal
from agent.senses import ideation
from agent.senses.feeds import FeedGatherer, FeedItem, _score

pytestmark = pytest.mark.asyncio


@pytest.fixture()
def journal(tmp_path):
    conn = db_mod.connect(tmp_path / "c.sqlite")
    yield Journal(conn)
    conn.close()


def _g(journal, **kw) -> FeedGatherer:
    return FeedGatherer(CompanionConfig(**kw), journal)


async def test_scoring_prefers_relevant_text():
    kws = {"agent", "memory", "llm"}
    assert _score("LLM agent memory architecture", kws) > _score("cooking recipes for pasta", kws)
    assert _score("anything", set()) == 0.0


async def test_dedup_on_reingest(journal):
    g = _g(journal)
    items = [FeedItem("arxiv", "id1", "T", "S", "u", "a", 0.5)]
    assert g._store(items) == 1
    assert g._store(items) == 0          # same ext_id ignored
    assert g.new_count() == 1


async def test_ideation_skips_small_batch_without_waking(journal):
    """The brain must NOT be invoked to discover there is nothing to think about."""
    g = _g(journal, ideation_min_batch=5)
    g._store([FeedItem("arxiv", f"i{i}", f"T{i}", "S", "u", "a", 0.4) for i in range(3)])

    class ExplodingBrain:
        async def waking(self, *a, **k):
            raise AssertionError("brain was woken for an under-sized batch")

    out = await ideation.ideation_cycle(ExplodingBrain(), journal,
                                        CompanionConfig(ideation_min_batch=5), None)
    assert out is None


async def test_shortlist_is_score_ordered_and_capped(journal):
    g = _g(journal)
    g._store([FeedItem("arxiv", f"i{i}", f"T{i}", "S", "u", "a", i / 100) for i in range(40)])
    text, ids = ideation.build_shortlist(journal, limit=10)
    assert len(ids) == 10
    assert "T39" in text and "T0" not in text   # highest scores first


async def test_mark_processed_prevents_reprocessing(journal):
    g = _g(journal)
    g._store([FeedItem("arxiv", "a1", "T", "S", "u", "a", 0.9)])
    _, ids = ideation.build_shortlist(journal)
    ideation.mark_processed(journal, ids)
    assert g.new_count() == 0
    _, ids2 = ideation.build_shortlist(journal)
    assert ids2 == []


async def test_prune_drops_only_old_processed(journal):
    g = _g(journal)
    g._store([FeedItem("arxiv", "old", "T", "S", "u", "a", 0.1),
              FeedItem("arxiv", "new", "T", "S", "u", "a", 0.1)])
    with journal.conn:
        journal.conn.execute("UPDATE feed_items SET status='processed', ts=? WHERE ext_id='old'",
                             (time.time() - 60 * 86400,))
    assert ideation.prune_feeds(journal, keep_days=21) == 1
    assert journal.conn.execute("SELECT COUNT(*) c FROM feed_items").fetchone()["c"] == 1


async def test_x_read_daily_cap_tracking(journal):
    g = _g(journal, x_read_daily_cap=10)
    assert g._x_reads_today() == 0
    g._add_x_reads(4)
    g._add_x_reads(3)
    assert g._x_reads_today() == 7      # budget = cap - this, enforced in gather()


async def test_x_disabled_by_default():
    cfg = CompanionConfig()
    assert cfg.x_read_enabled is False and cfg.x_follow_handles == []
