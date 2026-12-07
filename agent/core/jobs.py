"""The jobs Fred runs by the clock, and the one place that puts them on the scheduler.

Until 2026-12-02 these were closures inside runtime.mount_components (Gemini review CD-01):
no test could call one, so "does the brief send what waits", "is a Sunday the PC slept
through made up", "does housekeeping ask the owner about a finished trial" were checked by
reading source text, or not at all. The same functions, as a class whose parts are handed
to it. What each job does lives in its own module (senses/, memory/, selfmod/); here is
only when it runs, what it sends to the owner, and what it marks as done.
"""
from __future__ import annotations

import asyncio
from collections.abc import Awaitable, Callable
from typing import Any

from agent.common import lifecycle
from agent.common.config import CompanionConfig
from agent.common.lifecycle import RunState
from agent.common.logging_setup import get_logger
from agent.core import pending
from agent.core.pending import Periodic
from agent.memory import consolidation as consolidation_mod
from agent.memory import db
from agent.memory.episodic import Journal
from agent.selfmod import critique as critique_mod
from agent.selfmod import reflection as reflection_mod
from agent.selfmod import skills as skills_mod
from agent.senses import research as research_mod
from agent.senses.brief import morning_brief
from agent.senses.ideation import ideation_cycle
from agent.senses import work_review as work_review_mod

LOG = get_logger("companion.jobs", "agent.log")

RESEARCH_HOURS = (11, 16, 20)
IDEATION_HOURS = (13, 21, 17)  # spread across the day; count set by cfg.ideation_per_day
CONSOLIDATION_KEY = "consolidation_report"   # kv: last night's report, for the morning brief

Send = Callable[[str], Awaitable[Any]]


class Jobs:
    """Fred's scheduled jobs.

    Args:
        brain: Fred's brain.
        journal: The journal (the event loop's connection).
        cfg: Settings.
        scheduler: The scheduler the jobs are registered on.
        mail: The mail sense.
        gatherer: The feed gatherer.
        periodic: Marks of the weekly and monthly jobs (pending.Periodic).
        broker: The approval broker.
        send_to_owner: Sends the owner a plain message.
        send_card: Sends the owner a message with buttons.
        companion_server: Fred's own tool server.
        login_watch: Watches the Claude login (auth_watch.AuthWatch).
    """

    def __init__(self, *, brain: Any, journal: Journal, cfg: CompanionConfig, scheduler: Any,
                 mail: Any, gatherer: Any, periodic: Periodic, broker: Any,
                 send_to_owner: Send, send_card: Callable[..., Awaitable[Any]],
                 companion_server: Any, login_watch: Any) -> None:
        self.brain, self.journal, self.cfg, self.scheduler = brain, journal, cfg, scheduler
        self.mail, self.gatherer, self.periodic, self.broker = mail, gatherer, periodic, broker
        self.send_to_owner, self.send_card = send_to_owner, send_card
        self.companion_server, self.login_watch = companion_server, login_watch

    # ------------------------------------------------------------------ senses
    async def mail_poll(self) -> None:
        await self.mail.poll()

    async def gather_x(self) -> None:
        """FREE X gathering: topic search via local SearXNG + syndication reads. $0.

        The paid API path (x_reader.gather) still exists for account-level monitoring but
        stays off — topic discovery costs nothing and is the right shape for finding
        material worth the owner's attention.
        """
        from agent.senses.x_reader import gather_free
        topics = (self.cfg.interest_keywords or [])[:4]

        def _gather() -> int:
            # Same thread-affinity rule as resolve_bets: gather_free writes feed_items, so
            # it must not borrow the event loop's connection. This never crashed only
            # because discover_free has been returning nothing.
            conn = db.connect()
            try:
                return gather_free(Journal(conn), topics)
            finally:
                conn.close()

        kept = await asyncio.to_thread(_gather)
        if kept:
            LOG.info("free x gather staged %d candidates ($0)", kept)

    async def gather_feeds(self) -> None:
        """Cheap, frequent, NO LLM — this is what makes 'always exploring' affordable."""
        await self.gatherer.gather()

    # ------------------------------------------------------------------ night and morning
    async def consolidation(self) -> None:
        # Kept in the database: a restart between the night's consolidation and the
        # morning brief (an approved code change landing) used to lose the report.
        report = await consolidation_mod.consolidate(self.brain, self.journal, self.cfg,
                                                     self.companion_server)
        pending.kv_set(self.journal.conn, CONSOLIDATION_KEY, report or None)

    async def brief(self) -> None:
        report = pending.kv_get(self.journal.conn, CONSOLIDATION_KEY)
        pending.kv_set(self.journal.conn, CONSOLIDATION_KEY, None)
        text = await morning_brief(self.brain, self.journal, self.cfg, self.companion_server,
                                   report if isinstance(report, str) else None)
        if text:
            await self.send_to_owner("☀️ " + text)
        # Whatever still waits for his decision, once a day, with its buttons: 40 of Fred's
        # first 44 proposals expired as cards that had scrolled away overnight.
        waiting = self.broker.reminder()
        if waiting is not None:
            await self.send_card(*waiting)

    # ------------------------------------------------------------------ thinking by the clock
    async def research(self) -> None:
        if self.scheduler.proactive_budget_left() <= 0:
            LOG.info("research digest suppressed (proactive budget)")
            return
        digest = await research_mod.research_cycle(self.brain, self.journal, self.cfg,
                                                   self.companion_server)
        if digest:
            self.scheduler.spend_proactive()
            await self.send_to_owner("🔬 " + digest)

    async def ideation(self) -> None:
        if self.scheduler.proactive_budget_left() <= 0:
            LOG.info("ideation deferred (proactive budget spent)")
            return
        msg = await ideation_cycle(self.brain, self.journal, self.cfg, self.companion_server)
        if msg:
            self.scheduler.spend_proactive()
            await self.send_to_owner("💡 " + msg)

    def periodic_due(self, key: str, anchor: Any) -> bool:
        """True when this week's (month's) run of a job is still owed. Asked every day:
        a Sunday or a first of the month the PC slept through is made up the next day
        (it used to be skipped for a week or a month, with no line in any log)."""
        if self.periodic.first_time(key):
            return False        # no mark yet: counting starts today, nothing is made up
        return self.periodic.due(key, anchor)

    async def weekly_reflection(self) -> None:
        if not self.periodic_due("weekly-reflection", Periodic.last_weekday(6)):
            return
        report = await reflection_mod.weekly_reflection(self.brain, self.journal, self.cfg,
                                                        self.companion_server)
        self.periodic.done("weekly-reflection")
        if report:
            await self.send_to_owner("🪞 Weekly reflection:\n" + report)

    async def monthly_hindsight(self) -> None:
        if not self.periodic_due("monthly-hindsight", Periodic.first_of_month()):
            return
        report = await reflection_mod.monthly_hindsight(self.brain, self.journal, self.cfg,
                                                        self.companion_server)
        self.periodic.done("monthly-hindsight")
        if report:
            await self.send_to_owner("⏪ Monthly hindsight:\n" + report)

    async def work_review(self) -> None:
        if not self.periodic_due("work-review", Periodic.last_weekday(6)):      # Sundays
            return
        review = await work_review_mod.work_review(self.brain, self.journal, self.cfg,
                                                   self.companion_server)
        self.periodic.done("work-review")
        if review:
            await self.send_to_owner("🔍 Work review:\n" + review)

    async def self_critique(self) -> None:
        """Design decision, 2026-11-08: Fred criticises itself daily to push toward new capability.

        Not discretionary (yield mode would skip it all day while Claude Desktop is open),
        so a pause is honoured here instead.
        """
        if lifecycle.get_state() is not RunState.RUNNING:
            return
        text = await critique_mod.daily_critique(self.brain, self.journal, self.cfg,
                                                 self.companion_server)
        if text:
            await self.send_to_owner(text)

    # ------------------------------------------------------------------ housekeeping, no LLM
    async def resolve_bets(self) -> None:
        """Settle due predictions mechanically. No LLM in this path, by design.

        This runs in a worker thread because the resolvers do blocking HTTP, and so it
        needs its OWN sqlite connection. Connections are bound to the thread that made
        them, and handing this the event loop's journal failed 487 CONSECUTIVE TIMES over
        25 days with ProgrammingError. Nothing caught it: the tests call resolve_due
        directly (same thread), and the scheduler logged each traceback and carried on,
        so the ledger looked merely quiet instead of dead.
        """
        from agent.core import bets

        def _settle() -> dict[str, int]:
            conn = db.connect()                      # this thread's own handle
            try:
                return bets.resolve_due(Journal(conn))
            finally:
                conn.close()

        tally = await asyncio.to_thread(_settle)
        if tally.get("resolved"):
            LOG.info("resolved %d bets into outcome events", tally["resolved"])

    async def housekeeping(self) -> None:
        """Hourly: proposals that waited too long, old chat lines, commitments, skills."""
        self.broker.expire_stale()
        self.journal.prune_conversation()
        # Same hourly, LLM-free housekeeping: a commitment is kept the moment its proposal
        # exists, so the next waking's prompt must stop asking for it.
        critique_mod.settle(self.journal.conn)
        if self.scheduler.in_quiet_hours():
            # What follows writes to the owner (a skill that went off, a Keep card). This job
            # runs every hour, so it is done in the first hour of his day instead.
            return
        # Skills: end trials that passed on code's count, switch off what failed or was
        # not used for a month, and put to the owner the ones whose trial code could not settle.
        for line in skills_mod.housekeeping(self.journal.conn):
            await self.send_to_owner(line)
        for name in skills_mod.keep_due(self.journal.conn):
            answer = await self.broker.propose(
                skills_mod.KEEP_KIND, {"name": name},
                "its trial is over and code could not confirm it")
            if not answer.startswith("refused"):
                skills_mod.keep_asked(self.journal.conn, name)

    async def login_renewal(self) -> None:
        """Fred's own Claude token lasts about a year: one reminder two weeks before. No LLM."""
        await self.login_watch.remind_renewal()

    # ------------------------------------------------------------------ on the scheduler
    def register(self) -> None:
        """Put every job on the scheduler. Called once, at start."""
        cfg, scheduler = self.cfg, self.scheduler
        if cfg.mail_enabled:
            scheduler.add_interval("mail-poll", cfg.mail_poll_seconds, self.mail_poll,
                                   discretionary=False)
        # Housekeeping: cheap, essential (it owns the DB backup and decay), and never
        # contacts the owner — so it must NOT be yieldable. As discretionary it was skipped at
        # every retry while Claude Desktop sat open, and simply never ran.
        scheduler.add_daily("consolidation", cfg.consolidation_hour, 0, self.consolidation,
                            discretionary=False, user_facing=False, catch_up=True)
        scheduler.add_daily("morning-brief", cfg.morning_brief_hour, 0, self.brief,
                            discretionary=False, user_facing=False, catch_up=True)
        scheduler.add_daily("weekly-reflection", 4, 30, self.weekly_reflection,
                            discretionary=True, user_facing=False, catch_up=True)
        scheduler.add_daily("monthly-hindsight", 5, 30, self.monthly_hindsight,
                            discretionary=True, user_facing=False, catch_up=True)
        # Evening, so a whole day is in evidence and the commitment has the night's
        # wakings; it messages the owner, so it waits out quiet hours if a sleeping laptop
        # delays it.
        scheduler.add_daily("self-critique", cfg.self_critique_hour, 0, self.self_critique,
                            discretionary=False, user_facing=True, catch_up=True)
        # Sunday work review (the job itself no-ops on other days), late morning so there
        # is a week of commits to look at and the owner is likely around to react.
        scheduler.add_daily("work-review", 10, 30, self.work_review,
                            discretionary=True, user_facing=True, catch_up=True)
        # Fred's own Claude token runs out about a year after it was stored: one Telegram
        # reminder two weeks before (auth_watch). Cheap and LLM-free, so never yielded or
        # paused away; it messages the owner, so it waits out quiet hours.
        scheduler.add_daily("login-renewal", 10, 0, self.login_renewal,
                            discretionary=False, user_facing=True, catch_up=True)
        # Gathering stays on a cheap timer — it costs no tokens and simply keeps material
        # flowing in, like an organism's senses running whether or not it is thinking.
        # Always on: this path is free (search + syndication). cfg.x_read_enabled gates
        # only the PAID account-monitoring path inside x_reader.gather().
        scheduler.add_interval("gather-x", max(cfg.feed_gather_hours, 4.0) * 3600,
                               self.gather_x, discretionary=True, user_facing=False)
        scheduler.add_interval("gather-feeds", cfg.feed_gather_hours * 3600, self.gather_feeds,
                               discretionary=True, user_facing=False)
        # Thinking is NOT scheduled when autonomy is on: the attention loop wakes Fred when
        # its own drives demand it, and Fred picks its next wake time itself. The fixed
        # ideation/research jobs exist only as clockwork fallback if autonomy is disabled.
        if not cfg.autonomy_enabled:
            for hour in IDEATION_HOURS[:2]:
                scheduler.add_daily(f"ideation-{hour:02d}", hour, 15, self.ideation,
                                    discretionary=True, user_facing=True)
            for hour in RESEARCH_HOURS[:max(0, cfg.research_cycles_per_day)]:
                scheduler.add_daily(f"research-{hour:02d}", hour, 0, self.research,
                                    discretionary=True, user_facing=True)
        # Cheap, LLM-free, and never yielded: outcomes must land even while the owner works.
        scheduler.add_interval("resolve-bets", 1800, self.resolve_bets, discretionary=False)
        scheduler.add_interval("expire-approvals", 3600, self.housekeeping, discretionary=False)
