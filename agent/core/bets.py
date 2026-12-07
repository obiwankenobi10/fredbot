"""The bets ledger — where Fred writes down what it expects, before it finds out.

This is the organ the system was missing. Fred's `events` table declared an 'outcome' kind
from day one and, in eight days of operation, contained zero such rows: every "lesson" was
retrospective narration over a journal dump. That process is what produced its one
confirmed false belief ("short search queries work better") from six confounded samples.

A bet is pre-registration. The claim, the number and the horizon are committed BEFORE the
evidence exists, and a named pure-Python resolver settles it later. Fred cannot write the
answer, cannot choose the answer's shape after seeing the data, and cannot supply resolver
code — only pick a name from resolvers.RESOLVERS.

surprise = |observed - predicted| is the learning signal: large surprise means a belief was
wrong and deserves attention. Being wrong is not punished; failing to predict is.
"""
from __future__ import annotations

import sqlite3
import time
from typing import Any

from agent.common.logging_setup import get_logger
from agent.core.resolvers import RESOLVER_HELP, RESOLVERS

LOG = get_logger("companion.bets", "agent.log")

VALID_KINDS = ("skill", "belief", "change", "post", "prediction", "arm")
MAX_HORIZON_HOURS = 24 * 30
EXPIRY_GRACE_HOURS = 24 * 14      # unresolvable this long after the horizon -> expired

# ------------------------------------------------------------------------- scoring
# How a prediction is scored depends on what kind of number its resolver returns.
#
# Binary resolvers answer "did it happen" with 0.0 or 1.0, and Fred's prediction is a
# PROBABILITY. Those are scored with the Brier score (p - o)^2, because absolute error is
# not a proper scoring rule: for an event with true probability q, E|o - p| is minimised
# by reporting 0 or 1 — never q. The first version of this ledger used |o - p| and so
# mathematically rewarded overclaiming. On its first real resolution it filed Fred's
# honest 0.75 on a citation that turned out to be real under "wide of the mark ... worth
# learning from" and wrote the verdict WRONG — the exact opposite of what a calibration
# ledger is for. Brier is strictly proper: reporting your true belief is optimal.
BINARY_RESOLVERS = frozenset({"citation_exists", "link_alive", "claim_grounded",
                              "idea_survived", "cost_stable"})
# Unbounded quantities (likes + replies, denials per waking): relative error, so missing
# by 5 on a prediction of 3 is not scored like missing by 5 on a prediction of 300.
COUNT_RESOLVERS = frozenset({"x_engagement", "tool_denial_rate"})
# Proportions already on 0..1: plain absolute error.
RATE_RESOLVERS = frozenset({"waking_health"})
# At or above this a prediction missed. For a binary bet it means landing on the wrong
# side of a coin flip — an uninformative 0.5 scores exactly 0.25 whichever way it goes.
WRONG_AT = 0.25


def surprise_of(resolver: str, predicted: float, observed: float) -> float:
    """The learning signal on a common 0..1 scale, whatever the resolver returns."""
    p, o = float(predicted), float(observed)
    if resolver in BINARY_RESOLVERS:
        return (p - o) ** 2
    if resolver in COUNT_RESOLVERS:
        return min(1.0, abs(o - p) / max(abs(p), 1.0))
    return min(1.0, abs(o - p))


def outcome_text(bet: sqlite3.Row, observed: float, surprise: float) -> str:
    """The one place an outcome event's wording is produced, so it cannot drift."""
    verdict = "as predicted" if surprise < WRONG_AT else "WRONG"
    return (f"[{bet['kind']}] {bet['claim'][:180]} | predicted {bet['predicted']:.3f}, "
            f"observed {observed:.3f} ({verdict}) | metric={bet['metric']} "
            f"subject={str(bet['subject'])[:60]} resolver={bet['resolver']}")


def register(journal: Any, kind: str, subject: str, claim: str, metric: str,
             predicted: float, horizon_hours: float, resolver: str,
             note: str = "") -> str:
    """Record a prediction before acting. Returns a human-readable confirmation."""
    kind = (kind or "").strip().lower()
    resolver = (resolver or "").strip()
    if kind not in VALID_KINDS:
        return f"refused: kind must be one of {', '.join(VALID_KINDS)}"
    if resolver not in RESOLVERS:
        return ("refused: unknown resolver. Available:\n"
                + "\n".join(f"  {k} — {v}" for k, v in RESOLVER_HELP.items()))
    if not (claim or "").strip():
        return "refused: a bet needs a claim in your own words"
    try:
        predicted = float(predicted)
    except (TypeError, ValueError):
        return "refused: predicted must be a number"
    horizon_hours = max(0.5, min(float(horizon_hours or 24), MAX_HORIZON_HOURS))
    now = time.time()
    with journal.conn:
        cur = journal.conn.execute(
            "INSERT INTO bets(ts, kind, subject, claim, metric, predicted, horizon_ts, "
            "resolver, status, note) VALUES (?,?,?,?,?,?,?,?, 'open', ?)",
            (now, kind, str(subject or "")[:300], claim.strip()[:600], str(metric or "")[:200],
             predicted, now + horizon_hours * 3600, resolver, str(note or "")[:2000]))
    LOG.info("bet #%d registered: %s/%s predicted=%.3f resolver=%s in %.1fh",
             cur.lastrowid, kind, str(subject)[:40], predicted, resolver, horizon_hours)
    return (f"bet #{cur.lastrowid} registered: you predict {predicted} for '{metric}' "
            f"on {subject}, resolvable in {horizon_hours:.0f}h by {resolver}. "
            "You cannot change this prediction later.")


def resolve_due(journal: Any) -> dict[str, int]:
    """Settle every bet past its horizon. Pure code — no LLM anywhere in this path.

    Writes an events(kind='outcome') row per resolution, which is what finally gives the
    reflection drive something real to chew on.
    """
    now = time.time()
    rows = journal.conn.execute(
        "SELECT * FROM bets WHERE status='open' AND horizon_ts <= ?", (now,)).fetchall()
    tally = {"resolved": 0, "censored": 0, "expired": 0, "error": 0}
    for bet in rows:
        fn = RESOLVERS.get(bet["resolver"])
        if fn is None:                     # resolver removed since registration
            _close(journal, bet["id"], "error", None, "resolver no longer exists")
            tally["error"] += 1
            continue
        try:
            observed = fn(bet, journal)
        except Exception as e:             # noqa: BLE001 - one bad bet must not stop the rest
            LOG.warning("resolver %s failed on bet %d: %s", bet["resolver"], bet["id"], e)
            _close(journal, bet["id"], "error", None, f"{type(e).__name__}: {e}"[:200])
            tally["error"] += 1
            continue

        if observed is None:
            # Not measurable yet. Censored is NOT failure — only give up after the grace
            # period, so a quiet week never gets recorded as a bad outcome.
            if now - bet["horizon_ts"] > EXPIRY_GRACE_HOURS * 3600:
                _close(journal, bet["id"], "expired", None, "never became measurable")
                tally["expired"] += 1
            else:
                tally["censored"] += 1
            continue

        surprise = surprise_of(bet["resolver"], bet["predicted"], observed)
        _close(journal, bet["id"], "resolved", float(observed), "", surprise)
        journal.record("outcome", outcome_text(bet, float(observed), surprise),
                       provenance="system",
                       tags=f"outcome,{bet['kind']},surprise={surprise:.2f}")
        tally["resolved"] += 1
    if any(tally.values()):
        LOG.info("bets resolved: %s", tally)
    return tally


def _close(journal: Any, bet_id: int, status: str, observed: float | None,
           note: str = "", surprise: float | None = None) -> None:
    with journal.conn:
        journal.conn.execute(
            "UPDATE bets SET status=?, observed=?, resolved_ts=?, surprise=?, "
            "note=CASE WHEN ?='' THEN note ELSE ? END WHERE id=?",
            (status, observed, time.time(), surprise, note, note, bet_id))


def scoreboard(journal: Any, days: float = 30) -> str:
    """How well-calibrated Fred has actually been. Read-only, for prompts and /status."""
    since = time.time() - days * 86400
    rows = journal.conn.execute(
        "SELECT kind, predicted, observed, surprise, claim FROM bets "
        "WHERE status='resolved' AND resolved_ts >= ? ORDER BY surprise DESC",
        (since,)).fetchall()
    if not rows:
        open_n = journal.conn.execute(
            "SELECT COUNT(*) n FROM bets WHERE status='open'").fetchone()["n"]
        return f"No bets resolved yet ({open_n} open). Calibration unknown."
    hits = sum(1 for r in rows if (r["surprise"] or 0) < WRONG_AT)
    lines = [f"Resolved {len(rows)} bets in {days:.0f}d — {hits} close, "
             f"{len(rows) - hits} wide of the mark."]
    worst = [r for r in rows if (r["surprise"] or 0) >= WRONG_AT][:3]
    if worst:
        lines.append("Biggest surprises (these are the ones worth learning from):")
        lines += [f"  - {r['claim'][:110]} (predicted {r['predicted']:.2f}, "
                  f"got {r['observed']:.2f})" for r in worst]
    return "\n".join(lines)


def open_bets(journal: Any, limit: int = 10) -> list[sqlite3.Row]:
    return journal.conn.execute(
        "SELECT * FROM bets WHERE status='open' ORDER BY horizon_ts LIMIT ?",
        (limit,)).fetchall()
