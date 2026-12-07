"""Self-improvement loop: reflection triggers, weekly clustering, monthly hindsight.

Triggers implemented:
1. Waking failure -> immediate reflection event (recorded by the runtime ledger).
2. User correction -> the brain notes it via `remember` during chat (prompted by GENESIS).
3. Nightly consolidation (memory/consolidation.py).
4. Weekly deep reflection (here): cluster failures/corrections -> lessons + skill drafts.
5. Monthly SSA hindsight (here): review self-change commits vs outcomes -> propose reverts.

All outputs route through Class A tools (remember, draft_skill) or Class B proposals
(propose_change) — reflection can never bypass the gate.
"""
from __future__ import annotations

import datetime as dt
import subprocess
import time
from typing import Any

from agent.common import paths
from agent.common.config import CompanionConfig
from agent.common.logging_setup import get_logger
from agent.core import taint
from agent.core.approval import Gate
from agent.core.brain import Brain
from agent.core.companion_tools import SKILL_TOOL_NAMES
from agent.memory import context
from agent.memory.episodic import Journal

LOG = get_logger("companion.reflection", "agent.log")
CREATE_NO_WINDOW = 0x08000000

REFLECTION_TOOLS = frozenset({
    "mcp__companion__remember", "mcp__companion__recall", "mcp__companion__update_goals",
    "mcp__companion__draft_skill", "mcp__companion__propose_change",
}) | SKILL_TOOL_NAMES

DIGEST_MAX_DAYS = 14       # how far back "since the last reflection" may reach
DIGEST_LINE_CHARS = 300
DIGEST_LINES = 60
DIGEST_CHARS = 6000
# Fred's own earlier summaries. They are not news about the week being reviewed.
OWN_SUMMARY_TAGS = frozenset({"weekly", "work-review"})

WEEKLY_PROMPT = """Weekly deep reflection. Below: what your journal recorded since your
last weekly reflection ({since}), each line dated, plus your waking stats for the same
days. Code built both from the same period, so they describe the same week.

1. Cluster the failures — what keeps going wrong? What did the owner correct you on?
2. For each real pattern: store a lesson via `remember` (category 'fact' prefixed
   "LESSON:").
3. If a recurring situation deserves a PROCEDURE, write a skill draft (draft_skill).
4. If your POLICY itself is wrong somewhere, propose the edit (propose_change,
   kind=update_policy, with evidence).
5. Reply with a 3-6 line reflection summary for the owner, or QUIET_WEEK if genuinely nothing.

## Recorded since {since} (failures, refusals, self-critiques, outcomes)
{journal_dump}

## Waking stats since {since}
{stats}

## Your summary from last time, for comparison only
It is NOT news about this week: do not report it again. Use it only to say whether
something it named came back.
{previous}"""

HINDSIGHT_PROMPT = """Monthly hindsight (Schmidhuber's SSA rule): systematically UNDO
self-modifications not followed by improvement. Below: your self-change commits from the
last month and outcome signals from the journal.

For each self-change: did the following weeks show improvement (fewer failures, positive
The owner feedback) or not? For changes with NO improvement signal that plausibly caused
regressions, propose reverts via propose_change(kind=revert_self_change,
payload_json={{"sha": "<commit sha>"}}, evidence=<your reasoning>).
Anchor judgments in OWNER's signals (corrections, complaints, praise), never your own
self-assessment. Reply with a short report, or NOTHING_TO_UNDO.

## Self-change commits (newest first)
{commits}

## Outcome signals (journal)
{journal_dump}"""


def _self_change_commits(limit: int = 40) -> str:
    try:
        out = subprocess.run(
            ["git", "log", f"--max-count={limit}", "--grep=self-change", "--format=%h %ad %s",
             "--date=short"], cwd=str(paths.HOME), capture_output=True, text=True,
            creationflags=CREATE_NO_WINDOW, timeout=30)
        return out.stdout.strip() or "(no self-change commits yet)"
    except (OSError, subprocess.TimeoutExpired) as e:
        return f"(git log failed: {e})"


def _stats(journal: Journal, days: float) -> str:
    import time as _t
    rows = journal.conn.execute(
        "SELECT purpose, COUNT(*) n, SUM(1-ok) fails, COALESCE(SUM(cost_usd),0) cost "
        "FROM wakings WHERE ts > ? GROUP BY purpose", (_t.time() - days * 86400,)).fetchall()
    return "\n".join(f"- {r['purpose']}: {r['n']} runs, {r['fails']} failed, ${r['cost']:.2f}"
                     for r in rows) or "(no wakings)"


def weekly_digest(journal: Journal, now: float | None = None) -> tuple[str, str, float]:
    """(dated lines since the last weekly reflection, last time's own summary, start time).

    Until 2026-11-22 this was "every reflection and outcome event of the last 7 days". The
    reflection runs each Sunday at 04:30 and stores its own summary about a minute later,
    so that summary was always seven days minus a minute old: inside the window. Lines
    were printed oldest first without dates, so a quiet week's "journal" opened with, or
    consisted of, last week's summary (and last Sunday's work review). Fred reported it
    three times (2026-10-11, 10-19, 11-08, the last proven word for word) and wrote two
    workaround skills. Now the window starts where the last run ended, Fred's own
    summaries are left out and shown apart, and every line carries its date.
    """
    now = time.time() if now is None else now
    conn = journal.conn
    floor = now - DIGEST_MAX_DAYS * 86400
    # The last run that WORKED: a failed run reflected on nothing, so its week still counts.
    last_run = conn.execute("SELECT MAX(ts) FROM wakings WHERE purpose='weekly-reflection' "
                            "AND ok=1 AND ts < ?", (now,)).fetchone()[0]
    since = max(float(last_run), floor) if last_run else now - 7 * 86400
    rows = conn.execute(
        "SELECT ts, content, tags FROM events WHERE ts > ? AND ts <= ? AND kind IN "
        "('reflection','outcome') ORDER BY ts LIMIT 5000", (since, now)).fetchall()
    merged: dict[str, list[float]] = {}        # the same line many times is one line, counted
    for row in rows:
        if OWN_SUMMARY_TAGS & set(str(row["tags"]).split(",")):
            continue
        text = " ".join(str(row["content"]).split())[:DIGEST_LINE_CHARS]
        merged.setdefault(text, []).append(row["ts"])
    lines = []
    for text, stamps in merged.items():
        day = dt.datetime.fromtimestamp(stamps[0]).strftime("%a %d %b")
        times = f" (x{len(stamps)}, last {dt.datetime.fromtimestamp(stamps[-1]):%a %d %b})" \
            if len(stamps) > 1 else ""
        lines.append(f"- [{day}] {text}{times}")
    # Own summaries are out and repeats are merged BEFORE anything is cut, so sixty failed
    # wakings cannot push the one refusal that mattered out of the digest; and a cut says so.
    shown = lines[-DIGEST_LINES:]
    while len(shown) > 1 and sum(len(line) + 1 for line in shown) > DIGEST_CHARS:
        shown = shown[1:]
    if len(shown) < len(lines):
        shown.insert(0, f"({len(lines) - len(shown)} older lines not shown)")
    dump = "\n".join(shown) or ("(nothing was recorded in these days: no failures, refusals "
                                "or surprises)")
    last = conn.execute("SELECT ts, content FROM events WHERE kind='reflection' AND "
                        "tags='weekly' AND ts <= ? ORDER BY ts DESC LIMIT 1", (now,)).fetchone()
    previous = (f"[{dt.datetime.fromtimestamp(last['ts']):%a %d %b %Y}] "
                f"{' '.join(str(last['content']).split())[:500]}" if last else "(none yet)")
    return dump, previous, since


async def weekly_reflection(brain: Brain, journal: Journal, cfg: CompanionConfig,
                            companion_server: Any) -> str | None:
    dump, previous, since = weekly_digest(journal)
    days = max(1.0, (time.time() - since) / 86400)
    result = await brain.waking(
        WEEKLY_PROMPT.format(journal_dump=dump, stats=_stats(journal, days), previous=previous,
                             since=dt.datetime.fromtimestamp(since).strftime("%a %d %b %H:%M")),
        purpose="weekly-reflection", gate=Gate(allowlist=REFLECTION_TOOLS),
        system_prompt=context.build_system_prompt(cfg, purpose="weekly deep reflection",
                                                  journal=journal),
        tools=[], mcp_servers={"companion": companion_server}, max_turns=8)
    journal.record_waking("weekly-reflection", result.ok, result.cost_usd,
                          result.usage.get("input_tokens", 0) or 0,
                          result.usage.get("output_tokens", 0) or 0,
                          result.denied_tools, result.error)
    text = (result.text or "").strip()
    if not result.ok or not text or "QUIET_WEEK" in text:
        return None
    journal.record("reflection", f"Weekly reflection: {text[:400]}", provenance="self-inferred",
                   tags="weekly", private=taint.held(result))
    return text


async def monthly_hindsight(brain: Brain, journal: Journal, cfg: CompanionConfig,
                            companion_server: Any) -> str | None:
    events = journal.recent(hours=30 * 24, kinds=("reflection", "outcome", "exchange"), limit=50)
    dump = "\n".join(f"- {e.content[:150]}" for e in reversed(events))[:5000]
    result = await brain.waking(
        HINDSIGHT_PROMPT.format(commits=_self_change_commits(), journal_dump=dump),
        purpose="hindsight", gate=Gate(allowlist=REFLECTION_TOOLS),
        system_prompt=context.build_system_prompt(cfg, purpose="monthly SSA hindsight pass",
                                                  journal=journal),
        tools=[], mcp_servers={"companion": companion_server}, max_turns=6,
        # Its prompt quotes chat lines, which can hold what the owner pasted or linked.
        outside=("chat lines in my prompt",))
    journal.record_waking("hindsight", result.ok, result.cost_usd,
                          result.usage.get("input_tokens", 0) or 0,
                          result.usage.get("output_tokens", 0) or 0,
                          result.denied_tools, result.error)
    text = (result.text or "").strip()
    if not result.ok or not text or "NOTHING_TO_UNDO" in text:
        return None
    return text
