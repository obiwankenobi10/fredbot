"""Wake gate: do not pay for an explore waking when nothing I could act on has changed.

Pure code, zero tokens. Before each self-directed waking the attention loop asks
`check()`. It compares a small snapshot of the state Fred would act on (new feed items,
The owner's latest exchange, approvals pending/decided, bets that came due, the finds
folder) against the snapshot taken right AFTER the previous waking finished. Nothing
new -> skip, and look again later.

Fail-safe by design: any error, a missing or corrupt baseline, a stale baseline, or too
many skips in a row all mean WAKE. The gate can only ever save a waking; it can never
silence Fred for long.
"""
from __future__ import annotations

import json
import sqlite3
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

SNAPSHOT_KEY = "wake_gate_snapshot"
SKIPS_KEY = "wake_gate_skips"

FEED_DELTA_MIN = 10              # fewer new feed items than this is not "something new"
MAX_CONSECUTIVE_SKIPS = 6        # then wake anyway (a heartbeat, ~6-7h at RECHECK_SECONDS)
MAX_BASELINE_AGE = 12 * 3600     # never skip when the last real waking is older than this
RECHECK_SECONDS = 3600           # after a skip, look again in about an hour

_FIELDS = ("feed_max_id", "last_exchange_id", "approvals_pending", "approvals_decided",
           "bets_due")


@dataclass
class GateDecision:
    wake: bool
    reasons: list[str] = field(default_factory=list)
    snapshot: dict[str, Any] | None = None


def queue_signature(queue_dir: Path | None = None) -> list[int] | None:
    """(file count, newest mtime in seconds) of the finds folder, or None."""
    try:
        if queue_dir is None:
            from agent.common import paths
            queue_dir = paths.FINDS_DIR
        files = list(Path(queue_dir).glob("*.md"))
        newest = max((f.stat().st_mtime for f in files), default=0.0)
        return [len(files), int(newest)]
    except Exception:  # noqa: BLE001 - signature is optional; absence never blocks a wake
        return None


def _one(conn: sqlite3.Connection, sql: str, args: tuple = ()) -> int:
    row = conn.execute(sql, args).fetchone()
    return int(row[0] or 0) if row else 0


def take_snapshot(conn: sqlite3.Connection, *, now: float | None = None,
                  queue_sig: list[int] | None = None) -> dict[str, Any]:
    now = time.time() if now is None else now
    return {
        "taken_at": now,
        "feed_max_id": _one(conn, "SELECT MAX(id) FROM feed_items"),
        "last_exchange_id": _one(conn, "SELECT MAX(id) FROM events WHERE kind='exchange'"),
        "approvals_pending": _one(conn, "SELECT COUNT(*) FROM approvals WHERE status='pending'"),
        "approvals_decided": _one(conn, "SELECT COUNT(*) FROM approvals WHERE status!='pending'"),
        "bets_due": _one(conn, "SELECT COUNT(*) FROM bets WHERE status='open' AND horizon_ts<=?",
                         (now,)),
        "queue_sig": queue_sig,
    }


def diff(prev: Any, cur: dict[str, Any]) -> list[str]:
    """Reasons the state changed since `prev`; an empty list means nothing new."""
    if not isinstance(prev, dict) or any(k not in prev for k in _FIELDS + ("taken_at",)):
        return ["no usable baseline"]
    reasons: list[str] = []
    try:
        if cur["taken_at"] - float(prev["taken_at"]) > MAX_BASELINE_AGE:
            reasons.append("baseline older than 12h")
        if cur["feed_max_id"] < prev["feed_max_id"]:
            reasons.append("feed ids went backwards")
        elif cur["feed_max_id"] - prev["feed_max_id"] >= FEED_DELTA_MIN:
            reasons.append(f"{cur['feed_max_id'] - prev['feed_max_id']} new feed items")
        for key in _FIELDS[1:]:
            if cur[key] != prev[key]:
                reasons.append(f"{key} {prev[key]}->{cur[key]}")
        if cur.get("queue_sig") is not None and prev.get("queue_sig") is not None \
                and list(cur["queue_sig"]) != list(prev["queue_sig"]):
            reasons.append("queue folder changed")
    except Exception as e:  # noqa: BLE001 - malformed baseline: wake
        return [f"diff failed: {e}"]
    return reasons


def _load(conn: sqlite3.Connection, key: str) -> Any:
    row = conn.execute("SELECT value FROM kv WHERE key=?", (key,)).fetchone()
    return row[0] if row else None


def _store(conn: sqlite3.Connection, key: str, value: str) -> None:
    with conn:
        conn.execute("INSERT INTO kv(key,value) VALUES(?,?) ON CONFLICT(key) DO UPDATE SET value=?",
                     (key, value, value))


def check(conn: sqlite3.Connection, *, now: float | None = None,
          queue_sig: list[int] | None = None) -> GateDecision:
    """Should a self-directed waking run now? Never raises; any doubt means wake."""
    try:
        cur = take_snapshot(conn, now=now, queue_sig=queue_sig)
        raw = _load(conn, SNAPSHOT_KEY)
        try:
            prev = json.loads(raw) if raw else None
        except (ValueError, TypeError):
            prev = None
        reasons = diff(prev, cur)
        if reasons:
            return GateDecision(True, reasons, cur)
        skips_raw = _load(conn, SKIPS_KEY)
        try:
            skips = int(skips_raw) if skips_raw else 0
        except (ValueError, TypeError):
            skips = 0
        if skips >= MAX_CONSECUTIVE_SKIPS:
            return GateDecision(True, [f"heartbeat after {skips} skips"], cur)
        _store(conn, SKIPS_KEY, str(skips + 1))
        return GateDecision(False, [f"nothing new (skip {skips + 1}/{MAX_CONSECUTIVE_SKIPS})"], cur)
    except Exception as e:  # noqa: BLE001 - the gate must never be the reason Fred stays asleep
        return GateDecision(True, [f"gate error: {type(e).__name__}: {e}"], None)


def record_baseline(conn: sqlite3.Connection, *, now: float | None = None,
                    queue_sig: list[int] | None = None) -> None:
    """Call AFTER a waking finishes, so Fred's own writes and the feed items it consumed
    are part of the baseline and do not look like news next time."""
    try:
        _store(conn, SNAPSHOT_KEY, json.dumps(take_snapshot(conn, now=now, queue_sig=queue_sig)))
        _store(conn, SKIPS_KEY, "0")
    except Exception:  # noqa: BLE001 - no baseline just means the next check wakes
        pass
