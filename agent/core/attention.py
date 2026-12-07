"""The attention loop — Fred's free will, such as it is.

This replaces most of the clockwork. Instead of a scheduler deciding "it is 13:15, run the
ideation job", a cheap tick samples internal drives (drives.py, zero tokens) and, when
something has genuinely built up and metabolic energy remains, wakes Fred with an OPEN
prompt: here is your state, what do you want to do?

Fred chooses the action, does it with the tools it judges necessary, and ends by saying
when it wants to wake next — and optionally under what CONDITION (e.g. "when 20 new items
have piled up"). Nothing external tells it to be curious at 13:15.

What stays anchored to the clock, deliberately: the morning brief (it exists to meet
The owner's morning) and nightly consolidation (housekeeping during his sleep). Those are
circadian, not clockwork — an organism has those too.

Boundaries are unchanged: the approval gate, quiet hours for CONTACT (never for thought),
the proactive message budget, and the energy budget. Fred may think whenever it likes; it
may interrupt the owner only within the agreed budget.
"""
from __future__ import annotations

import asyncio
import json
import re
import time
from typing import Any

from agent.common import lifecycle
from agent.common.config import CompanionConfig
from agent.common.lifecycle import RunState
from agent.common.logging_setup import get_logger
from agent.core.approval import Gate
from agent.core.brain import Brain
from agent.core.companion_tools import (CHAT_TOOL_NAMES, GITHUB_TOOL_NAMES, HISTORY_TOOL_NAMES,
                                        PC_TOOL_NAMES, WRITE_TOOL_NAMES)
from agent.core.drives import WAKE_THRESHOLD, compute_drives, compute_energy
from agent.memory import context
from agent.memory.episodic import Journal
from agent.senses.ideation import (build_shortlist, mark_processed, prune_feeds,
                                   source_mix_text)
from agent.core import capabilities, replies, taint, wake_gate
from agent.senses.research import BOOK_TOOL_NAMES

LOG = get_logger("companion.attention", "agent.log")

TICK_SECONDS = 300              # cheap sample; no tokens spent here
MIN_GAP_SECONDS = 2700          # 45min floor between self-directed wakings (anti-thrash,
                                # and Fred shares the owner's subscription quota)
# Consecutive ticks (5 min each) the attention loop will stand aside for an active Claude
# session before acting regardless — 12 ticks = 1 hour. Yield is politeness, not a veto.
MAX_YIELD_DEFERRALS = 12
NEXT_WAKE_FILE_KEY = "attention_next_wake"

# What Fred may reach for during a free waking: its own memory/ideas, read-only PC and
# the web. Everything outward-facing still needs approval.
FREE_TOOLS = (CHAT_TOOL_NAMES | PC_TOOL_NAMES | BOOK_TOOL_NAMES | WRITE_TOOL_NAMES
              | GITHUB_TOOL_NAMES | HISTORY_TOOL_NAMES) | frozenset({
    "mcp__searxng__searxng_web_search",
    "mcp__searxng__web_url_read",
    "mcp__companion__set_next_waking",
})

FREE_WAKING_PROMPT = """You woke up because something in you built up — not because a timer
fired. Nobody has told you what to do with this waking.

## Your state right now
Drives (what is pulling at you): {drives}
Strongest: **{dominant}** ({dominant_value:.2f})
Energy: {energy}
Time: {now} ({daypart}){quiet_note}
New material waiting: {n_new} items
Your open ideas: {n_ideas}
Hours since you last talked with the owner: {h_talk:.1f}

## Material at the top of your queue
{shortlist}{source_mix}

## Your open ideas
{ideas}

## What you can do
Anything within your means: read the material properly (web_url_read on something that
deserves a real read, not just its abstract), search for something you're curious about,
look at the owner's work on disk, read his BOOKS (book_list to see
what he has, then book_convert once, then book_toc/book_search to locate and book_read_pages
to read just the relevant pages), think and record ideas, sharpen or kill old ideas, draft a
skill, propose a change, update your goals — or decide this waking isn't worth spending and
go back to sleep. Resting is a legitimate choice; so is spending a whole waking on one paper
or one repository because it interests you.

Read like someone with a finite attention span, because you have one: LOCATE before you
read. book_toc/book_search on a book, search_file on a long file, and only then pull the
pages that matter. Never haul a whole book or a 500-page document into your head at once —
that is how you burn a day's energy on one document and remember none of it. To read a
whole book, use reading sessions (schedule_reading): each has the book reader and your
notes, reads a section, and costs none of your day's energy.

You can now WRITE, not just read. If a waking produces something worth keeping — an
analysis, a report, a comparison — save it with write_file instead of dumping it into a
message. You can write into your own workspace/, and into finds/ and reports/.
Everything else on disk stays read-only.

The owner asked you to watch for five specific things. When you find one, stage it with
queue_source (lens = improve-fred | improve-setup | product | project | income) so it
reaches him as a reviewable entry in your finds folder rather than an interruption:
1. improve-fred    — something that could make YOU better
2. improve-setup   — something that could improve his own tools and setup
3. product         — something we could build a product, module or tool from
4. project         — something unique worth its own project, or usable as-is
5. income          — something that could actually produce income
Check list_queue first so you never stage the same find twice.

Follow what actually pulls you. You are not required to be productive, only honest.

## Ending this waking — two required steps
1. Call `set_next_waking` to choose when you wake again. This is not a formality: pick a
   SHORT interval if you're mid-thread and want to continue, a LONG one if you're satisfied
   or low on energy. You may also set a condition like "feed_items>=20" to wake on new
   material instead of on time. Pace your own life.
2. Then reply with your message for the owner — or the single word NOTHING if you don't want to
   reach him right now. (You may think freely; interrupting him is rationed{quiet_contact}.)"""

_NEXT_RE = re.compile(r"NEXT:\s*(\{.*\})\s*$", re.DOTALL | re.MULTILINE)


def _daypart(hour: int) -> str:
    if hour < 6:
        return "the small hours"
    if hour < 12:
        return "morning"
    if hour < 18:
        return "afternoon"
    return "evening"


class Attention:
    """Samples drives cheaply; wakes Fred to act on its own judgement."""

    def __init__(self, brain: Brain, journal: Journal, cfg: CompanionConfig,
                 companion_server: Any, scheduler: Any, send_to_owner: Any,
                 capability_requests: Any = None) -> None:
        self.capability_requests = capability_requests
        self.brain = brain
        self.journal = journal
        self.cfg = cfg
        self.companion_server = companion_server
        self.scheduler = scheduler
        self.send_to_owner = send_to_owner
        self.last_waking = 0.0
        self._chose_next_waking = False   # set when Fred calls set_next_waking itself
        self._yield_deferrals = 0         # consecutive ticks stood aside for the owner

    def next_waking_hook(self, minutes: float, why: str, condition: str) -> None:
        """Called by the set_next_waking tool — Fred pacing itself."""
        self._set_next_wake(minutes, condition)
        self._chose_next_waking = True
        LOG.info("Fred chose its next waking: %.0f min (%s) condition=%s", minutes, why, condition)

    # ------------------------------------------------------------- self-scheduling
    def _get_next_wake(self) -> tuple[float, str]:
        row = self.journal.conn.execute("SELECT value FROM kv WHERE key=?",
                                        (NEXT_WAKE_FILE_KEY,)).fetchone()
        if not row:
            return 0.0, "none"
        try:
            data = json.loads(row["value"])
            return float(data.get("at", 0)), str(data.get("condition", "none"))
        except (ValueError, TypeError):
            return 0.0, "none"

    def _set_next_wake(self, minutes: float, condition: str) -> None:
        payload = json.dumps({"at": time.time() + max(5.0, minutes) * 60,
                              "condition": condition or "none"})
        with self.journal.conn:
            self.journal.conn.execute(
                "INSERT INTO kv(key,value) VALUES(?,?) ON CONFLICT(key) DO UPDATE SET value=?",
                (NEXT_WAKE_FILE_KEY, payload, payload))

    def _condition_met(self, condition: str) -> bool:
        """Fred may wake on a state condition, not only a timer. Currently: feed_items>=N."""
        m = re.match(r"feed_items\s*>=\s*(\d+)", (condition or "").strip())
        if not m:
            return False
        n = self.journal.conn.execute(
            "SELECT COUNT(*) c FROM feed_items WHERE status='new'").fetchone()["c"]
        return n >= int(m.group(1))

    # --------------------------------------------------------------------- the loop
    async def run(self, stop_event: asyncio.Event) -> None:
        LOG.info("attention loop up (tick=%ds, threshold=%.2f)", TICK_SECONDS, WAKE_THRESHOLD)
        while not stop_event.is_set():
            await asyncio.sleep(TICK_SECONDS)
            try:
                await self._tick()
            except Exception:  # noqa: BLE001 - a bad tick must never end the loop
                LOG.exception("attention tick failed")
        LOG.info("attention loop down")

    async def _tick(self) -> None:
        if lifecycle.get_state() is not RunState.RUNNING:
            return
        if time.time() - self.last_waking < MIN_GAP_SECONDS:
            return

        drives = compute_drives(self.journal, self.cfg)
        energy = compute_energy(self.journal, self.cfg)
        dominant, value = drives.dominant()
        due_at, condition = self._get_next_wake()

        wants_time = due_at and time.time() >= due_at
        wants_condition = condition != "none" and self._condition_met(condition)
        wants_drive = value >= WAKE_THRESHOLD and not due_at

        if not (wants_time or wants_condition or wants_drive):
            return
        if not energy.can_act():
            LOG.info("attention: %s at %.2f but energy reserved for chat (%s)",
                     dominant, value, energy.as_text())
            return
        # Wake gate: nothing I could act on changed since the last waking -> do not pay
        # for one. Fail-safe (any doubt wakes); see core/wake_gate.py.
        decision = wake_gate.check(self.journal.conn, queue_sig=wake_gate.queue_signature())
        if not decision.wake:
            LOG.info("attention: wake gate skipped %s waking (%s)",
                     "self-scheduled" if wants_time else "drive/condition",
                     "; ".join(decision.reasons))
            # Look again in about wake_gate.RECHECK_SECONDS, not every tick.
            self.last_waking = time.time() + wake_gate.RECHECK_SECONDS - MIN_GAP_SECONDS
            return
        LOG.info("attention: wake gate open (%s)", "; ".join(decision.reasons))
        # Yield to the owner's interactive Claude sessions — but as a courtesy with a hard
        # ceiling, never as a cage. Unbounded yielding once suppressed every autonomous
        # waking for 8+ hours straight because Claude Desktop simply stays open.
        if self.cfg.yield_mode:
            from agent.scheduler import interactive_claude_running
            import psutil
            # in a worker thread: the look at the process list takes seconds
            if await asyncio.to_thread(interactive_claude_running, psutil.Process().pid):
                self._yield_deferrals += 1
                if self._yield_deferrals <= MAX_YIELD_DEFERRALS:
                    LOG.info("attention: deferring to the owner's session (%d/%d)",
                             self._yield_deferrals, MAX_YIELD_DEFERRALS)
                    return
                LOG.info("attention: yield ceiling reached (%d ticks) — acting anyway",
                         self._yield_deferrals)
        self._yield_deferrals = 0

        reason = ("self-scheduled" if wants_time else
                  f"condition:{condition}" if wants_condition else f"drive:{dominant}")
        LOG.info("attention: waking (%s) drives[%s] %s", reason, drives.as_text(), energy.as_text())
        self.last_waking = time.time()
        ran = await self._free_waking(drives, energy)
        # Baseline AFTER the waking, so what it wrote and consumed is not "news" next time.
        # Only after one that RAN: a waking that failed (no login, a timeout) saw nothing,
        # and until 2026-12-02 its baseline made the retry an hour later find "nothing
        # new", so the wake gate held Fred back for up to six hours.
        if ran:
            wake_gate.record_baseline(self.journal.conn, queue_sig=wake_gate.queue_signature())

    async def _free_waking(self, drives: Any, energy: Any) -> bool:
        """One waking of Fred's own. Returns True when it ran (the model answered)."""
        now = time.localtime()
        quiet = self.scheduler.in_quiet_hours()
        budget_left = self.scheduler.proactive_budget_left()
        may_contact = (not quiet) and budget_left > 0

        self._chose_next_waking = False
        shortlist, ids = build_shortlist(self.journal, limit=10)
        n_new = self.journal.conn.execute(
            "SELECT COUNT(*) c FROM feed_items WHERE status='new'").fetchone()["c"]
        ideas_rows = self.journal.conn.execute(
            "SELECT id, idea FROM ideas WHERE status='open' ORDER BY score DESC LIMIT 8").fetchall()
        ideas = "\n".join(f"- #{r['id']}: {r['idea'][:160]}" for r in ideas_rows) or "(none yet)"
        h_talk_row = self.journal.conn.execute(
            "SELECT MAX(ts) t FROM events WHERE kind='exchange'").fetchone()
        h_talk = 999.0 if not h_talk_row["t"] else (time.time() - h_talk_row["t"]) / 3600
        dominant, value = drives.dominant()

        prompt = FREE_WAKING_PROMPT.format(
            drives=drives.as_text(), dominant=dominant, dominant_value=value,
            energy=energy.as_text(), now=time.strftime("%H:%M", now),
            daypart=_daypart(now.tm_hour), n_new=n_new, n_ideas=len(ideas_rows),
            h_talk=h_talk, shortlist=shortlist, ideas=ideas,
            source_mix=source_mix_text(),
            quiet_note=" — quiet hours, the owner is probably asleep" if quiet else "",
            quiet_contact=(" and it is quiet hours, so hold anything non-urgent until morning"
                           if quiet else f"; {budget_left} interruptions left today"))

        # Route on what Fred is actually pulled toward (its dominant drive + the material
        # in front of it), plus anything it asked for last waking.
        routed = capabilities.route(f"{dominant} {shortlist[:1500]} {ideas[:800]}",
                                    purpose="explore research",
                                    requested=self.capability_requests.pop_all()
                                    if self.capability_requests else [])
        result = await self.brain.waking(
            prompt, purpose="explore",
            gate=Gate(allowlist=FREE_TOOLS, read_only_servers=frozenset(routed)),
            system_prompt=context.build_system_prompt(
                self.cfg, purpose="a waking of your own — you decide what to do with it",
                journal=self.journal),
            tools=[], mcp_servers={"companion": self.companion_server, **routed},
            max_turns=14,
            # The shortlist is raw text from feeds, right in the prompt: a skill written in
            # this waking never goes on without the owner's tap (selfmod/skills.py).
            outside=("feed items in my prompt",) if ids else ())
        self.journal.record_waking("explore", result.ok, result.cost_usd,
                                   result.usage.get("input_tokens", 0) or 0,
                                   result.usage.get("output_tokens", 0) or 0,
                                   result.denied_tools, result.error,
                                   turns=result.usage.get("num_turns", 0) or 0)
        if not result.ok:
            # The feed items it was shown stay new: it never read them. Until 2026-12-02
            # they were marked as read here, ten at a time, on every failed waking.
            LOG.warning("free waking failed: %s", result.error)
            self.journal.record("reflection", f"Waking 'explore' failed: {result.error}",
                                provenance="system", tags="failure")
            self._set_next_wake(60, "none")
            return False
        # Whatever it decided, the material it was shown is consumed.
        mark_processed(self.journal, ids)
        prune_feeds(self.journal)

        text = (result.text or "").strip()
        if self._chose_next_waking:
            LOG.info("free waking done; Fred set its own next waking")
        else:
            # Fell back: it didn't call the tool. Honor a NEXT: line if present, else default.
            minutes, why, condition = self._parse_next(text)
            self._set_next_wake(minutes, condition)
            LOG.info("free waking done; next in %.0fmin (fallback: %s) condition=%s",
                     minutes, why, condition)

        message = _NEXT_RE.sub("", text).strip()
        # NOTHING as the whole reply, its first line or its last line. Until 2026-12-02 any
        # reply that BEGAN with the word was dropped ("Nothing urgent, but paper X ..."),
        # and one that ended with it on a line of its own was sent with the word in it.
        if message and not replies.is_silent(message, "NOTHING"):
            # the budget is taken at the moment of sending, in one step
            if may_contact and self.scheduler.try_spend_proactive():
                await self.send_to_owner(message)
            else:
                # It wanted to say something but may not interrupt now — keep it as an idea
                # so the thought is not lost, and it can surface in the morning brief.
                self.journal.record("fact", f"HELD_FOR_MORNING: {message[:600]}",
                                    provenance="self-inferred", tags="held,idea",
                                    private=taint.held(result))
                LOG.info("message held (quiet=%s budget=%d)", quiet, budget_left)
        return True

    @staticmethod
    def _parse_next(text: str) -> tuple[float, str, str]:
        """Read Fred's own choice of next wake time; fall back to a sane default."""
        m = _NEXT_RE.search(text or "")
        if not m:
            return 90.0, "no NEXT line given", "none"
        try:
            data = json.loads(m.group(1))
            minutes = float(data.get("minutes", 90))
            minutes = min(max(minutes, 10.0), 12 * 60.0)  # 10min .. 12h
            return minutes, str(data.get("why", ""))[:120], str(data.get("condition", "none"))[:60]
        except (ValueError, TypeError):
            return 90.0, "unparseable NEXT line", "none"
