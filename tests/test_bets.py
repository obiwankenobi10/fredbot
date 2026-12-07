"""The bets ledger: pre-registration, and the invariants that keep the model out of scoring.

Context: `events(kind='outcome')` had ZERO rows in 8 days of operation while the schema
claimed to support it, and the resulting retrospective narration produced a confirmed false
belief. These tests exist to keep that hole closed.
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pytest

from agent.core import bets, resolvers
from agent.memory import db as db_mod
from agent.memory.episodic import Journal


@pytest.fixture()
def journal(tmp_path):
    conn = db_mod.connect(tmp_path / "b.sqlite")
    yield Journal(conn)
    conn.close()


def _register(journal, **kw):
    args = dict(kind="prediction", subject="explore", claim="wakings will stay healthy",
                metric="success rate", predicted=1.0, horizon_hours=0.5,
                resolver="waking_health")
    args.update(kw)
    return bets.register(journal, **args)


# ------------------------------------------------------------------ registration
def test_register_writes_prediction_before_outcome(journal):
    out = _register(journal)
    assert "registered" in out
    row = journal.conn.execute("SELECT * FROM bets").fetchone()
    assert row["status"] == "open"
    assert row["observed"] is None, "an outcome must not exist at registration time"
    assert row["predicted"] == 1.0
    assert row["horizon_ts"] > row["ts"], "the horizon must be in the future"


def test_unknown_resolver_refused(journal):
    out = _register(journal, resolver="ask_the_model_nicely")
    assert "refused" in out and "unknown resolver" in out
    assert journal.conn.execute("SELECT COUNT(*) c FROM bets").fetchone()["c"] == 0


def test_bad_kind_and_empty_claim_refused(journal):
    assert "refused" in _register(journal, kind="vibes")
    assert "refused" in _register(journal, claim="   ")


def test_horizon_is_clamped(journal):
    _register(journal, horizon_hours=99999)
    row = journal.conn.execute("SELECT * FROM bets").fetchone()
    assert row["horizon_ts"] - row["ts"] <= bets.MAX_HORIZON_HOURS * 3600 + 1


# --------------------------------------------------- the invariant that matters most
def test_no_resolver_calls_an_llm():
    """The whole design rests on this: scoring must be error-decorrelated from the model."""
    import inspect
    src = inspect.getsource(resolvers)
    for banned in ("brain.waking", "ClaudeSDKClient", "claude_agent_sdk", "anthropic"):
        assert banned not in src, f"resolvers.py must never invoke a model ({banned})"


def test_resolvers_are_a_closed_whitelist():
    """Fred names a resolver; it can never supply the code behind one."""
    assert set(resolvers.RESOLVERS) == set(resolvers.RESOLVER_HELP)
    for fn in resolvers.RESOLVERS.values():
        assert callable(fn)


# ------------------------------------------------------------------- resolution
def test_resolution_writes_an_outcome_event(journal):
    """The organ that was missing: outcome rows must actually appear."""
    _register(journal, predicted=1.0, horizon_hours=0.5)          # predict first...
    journal.record_waking("explore", True, 0.1, 100, 50, 0)       # ...then reality happens
    journal.conn.execute("UPDATE bets SET horizon_ts = ts - 1")   # make it due
    tally = bets.resolve_due(journal)
    assert tally["resolved"] == 1
    ev = journal.conn.execute("SELECT * FROM events WHERE kind='outcome'").fetchone()
    assert ev is not None, "resolution must write an outcome event"
    assert "predicted" in ev["content"] and "observed" in ev["content"]
    assert ev["provenance"] == "system"


def test_surprise_is_recorded_and_flags_a_wrong_belief(journal):
    _register(journal, predicted=1.0)                            # Fred bets on success
    journal.record_waking("explore", False, 0.1, 100, 50, 0)     # reality disagrees
    journal.conn.execute("UPDATE bets SET horizon_ts = ts - 1")
    bets.resolve_due(journal)
    row = journal.conn.execute("SELECT * FROM bets").fetchone()
    assert row["status"] == "resolved"
    assert row["observed"] == 0.0
    assert row["surprise"] == 1.0, "a confidently wrong prediction must register as surprise"
    ev = journal.conn.execute("SELECT content FROM events WHERE kind='outcome'").fetchone()
    assert "WRONG" in ev["content"]


def test_unmeasurable_is_censored_not_failure(journal):
    """Silence and absence must never be scored as a bad outcome."""
    _register(journal, subject="a-purpose-that-never-ran")
    journal.conn.execute("UPDATE bets SET horizon_ts = ts - 1")
    tally = bets.resolve_due(journal)
    assert tally["censored"] == 1 and tally["resolved"] == 0
    row = journal.conn.execute("SELECT * FROM bets").fetchone()
    assert row["status"] == "open", "censored bets stay open, they are not failures"
    assert row["observed"] is None


def test_censored_eventually_expires(journal):
    _register(journal, subject="never-happens")
    old = time.time() - (bets.EXPIRY_GRACE_HOURS + 48) * 3600
    journal.conn.execute("UPDATE bets SET ts=?, horizon_ts=?", (old, old))
    bets.resolve_due(journal)
    assert journal.conn.execute("SELECT status FROM bets").fetchone()["status"] == "expired"


def test_a_broken_resolver_does_not_stop_the_others(journal):
    _register(journal)
    _register(journal, claim="second bet")
    journal.record_waking("explore", True, 0.1, 100, 50, 0)
    journal.conn.execute("UPDATE bets SET horizon_ts = ts - 1")
    journal.conn.execute("UPDATE bets SET resolver='gone' WHERE id=1")
    tally = bets.resolve_due(journal)
    assert tally["error"] == 1 and tally["resolved"] == 1


def test_resolution_is_idempotent(journal):
    _register(journal)
    journal.record_waking("explore", True, 0.1, 100, 50, 0)
    journal.conn.execute("UPDATE bets SET horizon_ts = ts - 1")
    bets.resolve_due(journal)
    again = bets.resolve_due(journal)
    assert again["resolved"] == 0, "a settled bet must not be re-scored"
    n = journal.conn.execute("SELECT COUNT(*) c FROM events WHERE kind='outcome'").fetchone()["c"]
    assert n == 1


# ------------------------------------------------------------------- scoreboard
def test_scoreboard_reports_honestly(journal):
    assert "No bets resolved yet" in bets.scoreboard(journal)
    _register(journal, predicted=1.0, claim="I expect this to work")
    journal.record_waking("explore", False, 0.1, 100, 50, 0)
    journal.conn.execute("UPDATE bets SET horizon_ts = ts - 1")
    bets.resolve_due(journal)
    board = bets.scoreboard(journal)
    assert "wide of the mark" in board and "I expect this to work" in board


# ------------------------------------------------- the point of pre-registration
def test_evidence_predating_a_bet_is_not_counted(journal):
    """You cannot bet on something that already happened.

    This is the whole reason the ledger exists. If past wakings counted, Fred could
    register a prediction it already knew the answer to and score a perfect record —
    exactly the retrospective narration this replaces. Evidence must arrive AFTER
    the claim, so a bet with only history behind it is censored, not won.
    """
    journal.record_waking("explore", True, 0.1, 100, 50, 0)   # already true, before the bet
    _register(journal, predicted=1.0)
    journal.conn.execute("UPDATE bets SET horizon_ts = ts - 1")
    tally = bets.resolve_due(journal)
    assert tally["resolved"] == 0 and tally["censored"] == 1, (
        "a bet backed only by pre-existing evidence must not resolve")
    assert journal.conn.execute("SELECT observed FROM bets").fetchone()["observed"] is None


# ------------------------------------------------- the scoring rule must be PROPER
def test_every_resolver_has_a_scoring_class():
    """A new resolver must force a scoring decision, not silently fall into a default."""
    classified = bets.BINARY_RESOLVERS | bets.COUNT_RESOLVERS | bets.RATE_RESOLVERS
    assert set(resolvers.RESOLVERS) == classified, (
        f"unclassified: {set(resolvers.RESOLVERS) - classified}; "
        f"stale: {classified - set(resolvers.RESOLVERS)}")
    assert not (bets.BINARY_RESOLVERS & bets.COUNT_RESOLVERS), "a resolver has two classes"


def test_an_honest_correct_hedge_is_not_scored_as_wrong():
    """The bug that shipped: Fred said 0.75 on a citation that was real, and |o - p| = 0.25
    filed it under 'wide of the mark' with the verdict WRONG."""
    assert bets.surprise_of("citation_exists", 0.75, 1.0) < bets.WRONG_AT


def test_confident_and_wrong_is_the_worst_outcome():
    assert bets.surprise_of("claim_grounded", 1.0, 0.0) == 1.0
    assert bets.surprise_of("claim_grounded", 0.0, 1.0) == 1.0


def test_honesty_is_the_optimal_strategy():
    """The property that makes a scoring rule PROPER: for a true probability q, expected
    surprise is minimised by reporting q itself. Under |o - p| it was minimised at 0 or 1,
    which is a ledger that teaches overclaiming."""
    for q in (0.2, 0.5, 0.75, 0.9):
        def expected(p: float) -> float:
            return (q * bets.surprise_of("citation_exists", p, 1.0)
                    + (1 - q) * bets.surprise_of("citation_exists", p, 0.0))
        grid = [i / 100 for i in range(101)]
        best = min(grid, key=expected)
        assert abs(best - q) < 0.011, f"true belief {q} but the rule rewards reporting {best}"


def test_counts_are_scored_relative_to_the_prediction():
    """Missing by 5 on a prediction of 3 must not score like missing by 5 on 300."""
    small = bets.surprise_of("x_engagement", 3.0, 8.0)
    large = bets.surprise_of("x_engagement", 300.0, 305.0)
    assert small > large
    assert 0.0 <= small <= 1.0 and 0.0 <= large <= 1.0


def test_a_correct_hedge_resolves_as_predicted_end_to_end(journal):
    _register(journal, kind="belief", subject="2609.04198", claim="this paper is real",
              metric="exists", predicted=0.75, resolver="citation_exists")
    journal.conn.execute("UPDATE bets SET horizon_ts = ts - 1")
    import agent.core.resolvers as r
    original = r.RESOLVERS["citation_exists"]
    r.RESOLVERS["citation_exists"] = lambda bet, j: 1.0      # the paper exists; no network
    try:
        bets.resolve_due(journal)
    finally:
        r.RESOLVERS["citation_exists"] = original
    ev = journal.conn.execute("SELECT content FROM events WHERE kind='outcome'").fetchone()
    assert "as predicted" in ev["content"] and "WRONG" not in ev["content"]
