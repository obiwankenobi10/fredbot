"""Offline tests: episodic journal, identity blocks, chunker, lifecycle."""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pytest

from agent.common import paths
from agent.interfaces.telegram_io import chunk_text
from agent.memory import blocks
from agent.memory import db as db_mod
from agent.memory.episodic import Journal


@pytest.fixture()
def journal(tmp_path):
    conn = db_mod.connect(tmp_path / "test.sqlite")
    yield Journal(conn)
    conn.close()


def test_journal_record_and_fts(journal):
    journal.record("fact", "the owner prefers dark roast coffee in the morning",
                   provenance="user-said", tags="preference")
    journal.record("fact", "The backtester uses parquet OHLCV files",
                   provenance="user-said", tags="project")
    hits = journal.search("coffee morning")
    assert hits and "coffee" in hits[0].content
    snippet = journal.retrieval_snippet("what does the owner drink?")
    assert "coffee" in snippet


def test_journal_fts_hostile_query(journal):
    journal.record("fact", "quoted content test", provenance="system")
    # FTS5 operators/quotes in user text must not crash retrieval
    assert isinstance(journal.search('AND OR NOT "unclosed ('), list)


def test_waking_ledger(journal):
    journal.record_waking("chat", True, 0.01, 1000, 200, 0)
    tokens, cost = journal.tokens_today()
    assert tokens == 1200 and cost == pytest.approx(0.01)


@pytest.fixture()
def refused_before_the_disk(monkeypatch):
    """These tests name Fred's real identity files. A write that is not refused fails the
    test here, before it can reach GOALS.md, GENESIS.md or supervisor.py."""
    def reached(*_a, **_k):
        raise AssertionError("a block write that must be refused reached the disk")
    monkeypatch.setattr(blocks, "atomic_write_text", reached)


def test_block_cap_enforced(refused_before_the_disk):
    with pytest.raises(blocks.BlockError):
        blocks.write_block(paths.GOALS_FILE, "x" * 5000, reason="test")


def test_protected_block_refused(refused_before_the_disk):
    with pytest.raises(blocks.BlockError):
        blocks.write_block(paths.GENESIS_FILE, "takeover", reason="test")
    with pytest.raises(blocks.BlockError):
        blocks.append_block(paths.GENESIS_FILE, "sneaky", reason="test")


def test_unknown_block_refused(refused_before_the_disk):
    with pytest.raises(blocks.BlockError):
        blocks.write_block(paths.HOME / "supervisor.py", "x", reason="test")


def test_chunker_boundaries():
    text = "\n\n".join(f"paragraph {i} " + "word " * 300 for i in range(6))
    chunks = chunk_text(text)
    assert all(len(c) <= 3900 for c in chunks)
    assert "".join(c.replace("\n", " ") for c in chunks).count("paragraph") == 6


def test_chunker_short():
    assert chunk_text("hi") == ["hi"]
    assert chunk_text("") == []
