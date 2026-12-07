"""Drives and metabolism — why Fred wakes, computed WITHOUT spending a single token.

A scheduled task makes an agent act because a clock fired. A living process acts because
something in it builds up. This module models that build-up: internal pressures that rise
from real state (unread material, silence, unprocessed failures) and decay when satisfied.

The attention loop samples these cheaply and often; the brain is only woken when some
drive genuinely demands it. Freedom is real here — Fred chooses WHAT to do — but it is
bounded by metabolism: a finite daily token energy budget it spends at its own discretion.
That constraint is not a limitation on the metaphor, it is the metaphor.
"""
from __future__ import annotations

import datetime as dt
import time
from dataclasses import asdict, dataclass

from agent.common.config import CompanionConfig
from agent.memory import db
from agent.memory.episodic import Journal

# A drive at/above this level is worth waking for.
WAKE_THRESHOLD = 0.60
# Energy floor kept in reserve so Fred always has room to answer the owner and to do the
# cheap housekeeping wakings, no matter how enthusiastically it spent the day exploring.
CHAT_RESERVE_FRACTION = 0.25

# Wakings the owner triggered are excluded from the energy budget (see compute_energy) and
# from the autonomous count budget: his conversation is never rationed, and it never
# rations Fred. Which waking he started is stored with the waking (wakings.user_initiated,
# set from Brain's own result); the names below only cover rows without that flag.
USER_INITIATED_PURPOSES: tuple[str, ...] = db.USER_INITIATED_PURPOSES


# A reading session (runtime.reading_hook, config free_book_reading). The day before this
# was added Fred had promised a 1,048-page book in ten sessions and had spent the whole
# day's energy by 04:07; the book alone is about a quarter of a day's allowance.
READING_PURPOSE = "reading"


@dataclass
class Drives:
    """Internal pressures, each roughly 0..1+ (may exceed 1 when badly neglected)."""

    curiosity: float = 0.0      # unread material piled up / long time unexplored
    social: float = 0.0         # long silence with the owner, or unshared good ideas
    reflection: float = 0.0     # failures and corrections not yet learned from
    order: float = 0.0          # journal grown untidy since last consolidation
    restlessness: float = 0.0   # simply hasn't done anything in a while

    def dominant(self) -> tuple[str, float]:
        items = asdict(self)
        name = max(items, key=lambda k: items[k])
        return name, items[name]

    def as_text(self) -> str:
        return " · ".join(f"{k}={v:.2f}" for k, v in asdict(self).items())


def _hours_since(journal: Journal, sql: str, args: tuple = ()) -> float:
    row = journal.conn.execute(sql, args).fetchone()
    last = row[0] if row and row[0] else None
    return 999.0 if not last else max(0.0, (time.time() - float(last)) / 3600.0)


def compute_drives(journal: Journal, cfg: CompanionConfig) -> Drives:
    """Derive current drive levels from stored state. Pure SQL — costs nothing."""
    # Curiosity: material waiting + time since Fred last explored anything.
    new_items = journal.conn.execute(
        "SELECT COUNT(*) c FROM feed_items WHERE status='new'").fetchone()["c"]
    h_explore = _hours_since(
        journal, "SELECT MAX(ts) FROM wakings WHERE purpose IN ('ideation','research','explore')")
    curiosity = min(1.5, new_items / 25.0 + min(h_explore, 24.0) / 24.0 * 0.6)

    # Social: silence with the owner, amplified by good unshared ideas.
    h_talk = _hours_since(journal, "SELECT MAX(ts) FROM events WHERE kind='exchange'")
    good_unshared = journal.conn.execute(
        "SELECT COUNT(*) c FROM ideas WHERE status='open' AND score >= 0.7").fetchone()["c"]
    social = min(1.5, min(h_talk, 48.0) / 30.0 + good_unshared * 0.15)

    # Reflection: failures/corrections since the last reflective waking. The daily
    # self-critique is one, and its own record must not count as unprocessed.
    h_reflect = _hours_since(
        journal, "SELECT MAX(ts) FROM wakings WHERE purpose IN "
                 "('weekly-reflection','reflection','hindsight','self-critique')")
    unprocessed_failures = journal.conn.execute(
        "SELECT COUNT(*) c FROM events WHERE kind='reflection' AND ts > ?",
        (time.time() - max(h_reflect, 1.0) * 3600,)).fetchone()["c"]
    reflection = min(1.5, unprocessed_failures * 0.25 + min(h_reflect, 168.0) / 168.0 * 0.5)

    # Order: raw events accumulated since the last consolidation.
    h_consol = _hours_since(journal, "SELECT MAX(ts) FROM wakings WHERE purpose='consolidation'")
    raw_events = journal.conn.execute(
        "SELECT COUNT(*) c FROM events WHERE ts > ?",
        (time.time() - min(h_consol, 72.0) * 3600,)).fetchone()["c"]
    order = min(1.5, raw_events / 40.0 + min(h_consol, 48.0) / 48.0 * 0.4)

    # Restlessness: any waking at all, however small.
    h_any = _hours_since(journal, "SELECT MAX(ts) FROM wakings")
    restlessness = min(1.2, min(h_any, 12.0) / 12.0)

    return Drives(curiosity=round(curiosity, 3), social=round(social, 3),
                  reflection=round(reflection, 3), order=round(order, 3),
                  restlessness=round(restlessness, 3))


@dataclass
class Energy:
    """Fred's metabolic budget for the day, in tokens."""

    spent: int
    budget: int

    @property
    def left(self) -> int:
        return max(0, self.budget - self.spent)

    @property
    def fraction_left(self) -> float:
        return self.left / self.budget if self.budget else 0.0

    def can_act(self) -> bool:
        """Free action allowed only above the chat reserve — the owner always gets answers."""
        return self.fraction_left > CHAT_RESERVE_FRACTION

    def as_text(self) -> str:
        return (f"{self.left:,} of {self.budget:,} tokens left today "
                f"({self.fraction_left * 100:.0f}%)")


def compute_energy(journal: Journal, cfg: CompanionConfig) -> Energy:
    """Tokens Fred spent on ITS OWN activity since local midnight, vs its daily allowance.

    Wakings the owner initiated are excluded on purpose. Counting them here would mean a long
    conversation starves Fred's autonomy: measured 2026-08-29, chat had consumed 1.66M of
    a 2M budget while self-directed work used only 107k, which pushed the attention loop
    under its reserve and left a self-scheduled waking 11 hours overdue. Talking to Fred
    must never be what stops Fred from thinking.
    """
    midnight = dt.datetime.now().replace(hour=0, minute=0, second=0, microsecond=0).timestamp()
    left_out = (READING_PURPOSE,) if getattr(cfg, "free_book_reading", True) else ("",)
    row = journal.conn.execute(
        "SELECT COALESCE(SUM(input_tokens + output_tokens), 0) t FROM wakings "
        "WHERE ts > ? AND COALESCE(user_initiated, 0) = 0 AND purpose != ?",
        (midnight, left_out[0])).fetchone()
    return Energy(spent=int(row["t"]), budget=int(cfg.daily_token_energy))
