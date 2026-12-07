"""Component mounting: the order in which Fred's parts are built and handed to each other.

Since 2026-12-02 this file holds the wiring only. What the parts do is in their own
modules, each of which a test can call:
  answering the owner            agent/core/chat.py (ChatHandler)
  what an approval carries out  agent/core/executors.py (Executors)
  what runs by the clock     agent/core/jobs.py (Jobs)
  reading sessions           agent/core/reading.py (ReadingSession)
  work that waits            agent/core/pending.py, agent/core/wakeups.py
  failures told to the owner     agent/core/health.py
Still here, because they tie several parts together: the waking Fred schedules for
himself, the /status text, and the start itself.
"""
from __future__ import annotations

import asyncio
import time
from typing import Any

from agent.common.config import CompanionConfig
from agent.common.config import save as cfg_save
from agent.common.logging_setup import get_logger
from agent.core import capabilities, health, pending, replies, taint
from agent.core import reading as reading_mod
from agent.core import wakeups as wakeups_mod
from agent.core.approval import Broker, Gate
from agent.core.attention import FREE_TOOLS, Attention
from agent.core.brain import Brain, WakingResult
from agent.core.chat import INBOX_KEY, ChatHandler
from agent.core.companion_tools import build_companion_server
from agent.core.drives import compute_drives, compute_energy
from agent.core.executors import BOOT_NOTE_KEY, Executors
from agent.core.jobs import Jobs
from agent.core.pending import CapabilityRequests, Periodic, ReadingPlan
from agent.core.wakeups import Wakeups
from agent.interfaces.local_server import LocalServer
from agent.interfaces.telegram_io import TelegramInterface
from agent.memory import context, genesis
from agent.memory.episodic import Journal
from agent.scheduler import Scheduler
from agent.selfmod import critique as critique_mod
from agent.selfmod import dev_score
from agent.selfmod import skills as skills_mod
from agent.senses.feeds import FeedGatherer
from agent.senses.mail import MailSense

LOG = get_logger("companion.runtime", "agent.log")

# MCP routing lives in agent.core.capabilities (measured schema costs documented there):
# cheap Python selects which of the owner's 30+ servers each waking needs.


async def mount_components(stop_event: asyncio.Event, tasks: list[asyncio.Task],
                           cfg: CompanionConfig,
                           cleanup: list[Any] | None = None) -> None:
    """Mount all runtime components onto the main loop.

    cleanup: closing steps (async, no arguments) that main.shut_down runs after the tasks
    are stopped: close Telegram, close the local port, stop the jobs, close the database.
    """
    cleanup = cleanup if cleanup is not None else []
    brain = Brain(cfg)
    journal = Journal()
    scheduler = Scheduler(cfg)
    mail = MailSense(cfg, journal)
    gatherer = FeedGatherer(cfg, journal)
    periodic = Periodic(journal.conn)

    def ledger(purpose: str, result: WakingResult) -> None:
        """Record every waking; failures also become reflection events (trigger #1)."""
        journal.record_waking(purpose, result.ok, result.cost_usd,
                              result.usage.get("input_tokens", 0) or 0,
                              result.usage.get("output_tokens", 0) or 0,
                              result.denied_tools, result.error,
                              turns=result.usage.get("num_turns", 0) or 0,
                              user_initiated=result.user_initiated)
        if not result.ok:
            journal.record("reflection", f"Waking '{purpose}' failed: {result.error}",
                           provenance="system", tags="failure")

    # ---- Class B executors (deterministic, spec-driven, restart-safe) ----------
    # What an approval carries out is agent/core/executors.py (Executors). Telegram, the
    # broker and the attention loop are built further down, so it is handed ways to reach
    # them, not the things themselves.
    actions = Executors(
        journal=journal, brain=brain, cfg=cfg,
        send_to_owner=lambda text: telegram.send_to_owner(text),
        bring_forward=lambda minutes, why, condition: next_waking_hook(minutes, why, condition),
        busy=lambda: brain.busy or telegram.busy or broker.busy,
        spawn=lambda coro, name: tasks.append(asyncio.create_task(coro, name=name)))

    async def send_card(text: str, buttons: list[list[tuple[str, str]]] | None,
                        approval_id: str | None = None) -> bool:
        """Send the owner a message with buttons. approval_id marks it as that proposal's card,
        so a reply to it can be tied to the proposal."""
        markup = None
        if buttons:
            from telegram import InlineKeyboardButton, InlineKeyboardMarkup
            markup = InlineKeyboardMarkup([[InlineKeyboardButton(t, callback_data=d)
                                            for t, d in row] for row in buttons])
        return await telegram.send_to_owner(text, reply_markup=markup, card_id=approval_id)

    broker = Broker(journal.conn, send_card, actions.table(), enrichers=actions.enrichers(),
                    on_denied=actions.on_denied, undoers=actions.undoers(),
                    reviewer=actions.review)
    # Approved proposals the last process was carrying out when it stopped.
    actions.take_back_interrupted(broker.fail_interrupted())

    # After the interrupted ones were taken back, so a half-switched-on file is not adopted.
    found_skills = skills_mod.adopt_existing(journal.conn)

    # ---- self-wakeup plumbing (the companion may start conversations) ----------
    SELF_WAKING_TURNS = 14      # as a free waking (attention.py)

    async def wakeup_failed(note: str, promised: bool, why: str,
                            private: bool = False) -> None:
        """A waking Fred scheduled did not run. He is told in his journal, and the owner too
        when it was promised to him: on 2026-12-01 a fix promised "in 20 minutes" was
        refused by the daily count and neither of them ever heard of it."""
        journal.record("reflection", f"A waking I scheduled for myself did NOT run ({why}). "
                       f"Its note: {note[:400]}"
                       + (" I scheduled it while talking to the owner, so he was waiting for it. "
                          "The work is not done." if promised else ""),
                       provenance="system", tags="wakeup,failed", private=private)
        if promised:
            await telegram.send_to_owner("I could not start the follow-up I promised you "
                                         f"({why}), so this is not done yet: {note[:200]}")

    async def self_waking(planned: dict[str, Any]) -> None:
        """One waking Fred scheduled has come due (agent/core/wakeups.py)."""
        note, promised = str(planned["note"]), bool(planned["promised"])
        # The note was written by the waking that scheduled this one. What is stored of
        # it here is stored after that waking's mark was cleared, so it is said again.
        private = bool(planned.get("private"))
        if not promised:
            # Spend a proactive slot on RUN, not just on send — otherwise a QUIET-replying
            # self-wakeup that reschedules itself is a free loop that can drain the whole
            # daily waking budget. This bounds his own wakeups to the proactive budget.
            if scheduler.proactive_budget_left() <= 0:
                journal.record("action", f"Self-wakeup suppressed (budget): {note[:150]}",
                               provenance="system", tags="wakeup", private=private)
                return
            scheduler.spend_proactive()
        # The reach of a free waking (files, web, books, his workspace) plus any server
        # he asked for. Until 2026-11-28 a waking he scheduled had only his memory tools
        # and 8 steps: three wakings scheduled to read a book could not open it, and the
        # request he made in each was only ever honoured by the next chat.
        routed = capabilities.route(note, purpose="self-wakeup",
                                    requested=capability_requests.pop_all())
        servers = {"companion": companion_server, **routed}
        system = context.build_system_prompt(cfg, purpose="self-scheduled waking",
                                             journal=journal)
        if promised:
            task = ("You scheduled this waking while talking with the owner, so it is a promise "
                    f"to him and he is waiting for the result. Your note: {note}\n\n"
                    "You have what a free waking has: files, the web, books, your workspace. "
                    "Do the work the note is about now, in this waking. Then reply with the "
                    "message for the owner: what you did, or plainly what stopped you. Do not "
                    "reply QUIET.")
        else:
            task = (f"You scheduled this waking for yourself. Your note: {note}\n\n"
                    "You have what a free waking has: files, the web, books, your workspace. "
                    "Do the work the note is about. If the outcome is worth the owner's "
                    "attention, reply with the message you want to send him. If not, reply "
                    "exactly: QUIET")
        result = await brain.waking(
            task, purpose="self-wakeup",
            gate=Gate(allowlist=FREE_TOOLS, read_only_servers=frozenset(routed)),
            system_prompt=system, tools=[], mcp_servers=servers,
            max_turns=SELF_WAKING_TURNS,
            # The note was written inside the waking that scheduled this one. If that waking
            # had read outside content, so may the note: this waking starts with that mark,
            # and a skill written in it needs the owner's tap (selfmod/skills.py).
            outside=((("a note I wrote after outside reading",)
                      if planned.get("after_reading") else ())
                     + ((taint.PRIVATE,) if planned.get("private") else ())),
            counted=not promised)           # a promise is not refused by the daily count,
        ledger("self-wakeup", result)       # and still runs on the waking model
        if not result.ok:
            await wakeup_failed(note, promised, result.error or "the waking failed", private)
            return
        result, _, _ = await chat_handler.continue_with_requested(
            result, servers, frozenset(routed), purpose="self-wakeup",
            allowlist=FREE_TOOLS, system=system, max_turns=SELF_WAKING_TURNS)
        text = (result.text or "").strip()
        if result.ok and text and not replies.is_silent(text, "QUIET"):
            await telegram.send_to_owner(text)
        elif promised:
            # He was told a follow-up would come. Silence is not an answer to a promise.
            await wakeup_failed(note, True, result.error
                                or "the waking ended without a message for you",
                                private or taint.held(result))

    wakeups = Wakeups(scheduler, journal.conn, self_waking)
    wakeups.restore()       # what was waiting when the last process stopped

    def wakeup_hook_capped(minutes: float, note: str) -> str:
        """The schedule_wakeup tool. Returns what really happened, and the tool passes it on:
        until 2026-12-02 it answered "scheduled" whatever happened here."""
        promised = brain.serving_owner      # scheduled inside a chat with the owner: a promise
        if not promised and scheduler.proactive_budget_left() <= 0:
            journal.record("action", "Self-wakeup request refused (proactive budget spent)",
                           provenance="system", tags="wakeup")
            return (f"{wakeups_mod.NOT}: today's budget for wakings you start yourself is "
                    "spent. Do the work now, or leave it for your next ordinary waking.")
        return wakeups.plan(minutes * 60, note, promised=promised,
                            after_reading=bool(taint.outside()), private=taint.private())

    # Attention is constructed later (it needs telegram.send_to_owner), but the tool server
    # needs its self-scheduling hook now — route through a mutable holder.
    attention_holder: dict[str, Any] = {}

    capability_requests = CapabilityRequests(journal.conn)      # kept across a restart
    chat_handler = ChatHandler(
        brain=brain, journal=journal, cfg=cfg, broker=broker,
        capability_requests=capability_requests, ledger=ledger, send_card=send_card,
        send_to_owner=lambda text: telegram.send_to_owner(text))

    def next_waking_hook(minutes: float, why: str, condition: str) -> None:
        att = attention_holder.get("attention")
        if att is not None:
            att.next_waking_hook(minutes, why, condition)

    # ---- reading sessions: a book, outside the daily allowance -----------------
    # The session itself is agent/core/reading.py; the one that waits is kept in the
    # database by pending.ReadingPlan and put back at boot.
    def reading_hook(minutes: float, book: str, note: str) -> str:
        """The schedule_reading tool. Returns '' when it is scheduled, else why not."""
        if reading_plan.stalled():
            return reading_mod.STALLED
        # Scheduled after reading a file from outside the project roots: the note may hold
        # what the file said, so the session starts with the same mark.
        return reading_plan.plan(minutes, book, note, private=taint.private())

    companion_server = build_companion_server(journal, wakeup_hook=wakeup_hook_capped,
                                              broker=broker,
                                              next_waking_hook=next_waking_hook,
                                              capability_request_hook=capability_requests.add,
                                              reading_hook=reading_hook)
    reading_session = reading_mod.ReadingSession(
        brain, journal, cfg, scheduler, lambda text: telegram.send_to_owner(text),
        companion_server, ledger)
    reading_plan = ReadingPlan(
        scheduler, journal.conn, reading_session.run,
        min_minutes=reading_mod.READING_MIN_MINUTES, idle_limit=reading_mod.READING_IDLE_LIMIT,
        stall_seconds=reading_mod.READING_STALL_SECONDS, on_stall=reading_session.stopped)
    reading_session.plan = reading_plan
    reading_plan.restore()      # the session that was waiting when the last process stopped

    # ---- conversation ----------------------------------------------------------
    # Answering the owner is agent/core/chat.py (ChatHandler): the approval gate first, then
    # the waking, a further turn for a server he asked for, the check-first turn, and at
    # boot the message that never got its answer.
    chat_handler.companion_server = companion_server

    async def on_callback(data: str) -> str | None:
        """A tap on a card: tell him the outcome, then show whatever else still waits (a tap
        on one row of a list removes that whole list's buttons)."""
        outcome = await broker.handle_callback(data)
        if outcome:
            await telegram.send_to_owner(outcome)
            waiting = broker.reminder()
            if waiting is not None:
                await send_card(*waiting)
        return None

    telegram = TelegramInterface(cfg, stop_event, chat_handler.chat, on_callback=on_callback,
                                 pre_message=chat_handler.pre_message)
    # Messages that wait for the brain are in Telegram's memory only until their turn
    # comes. A planned restart waits for them; a crash or a kill did not: they were gone.
    # They are written down here, and at boot what is left is answered (below).
    telegram.on_inbox_change = lambda waiting: pending.kv_set(
        journal.conn, INBOX_KEY, {"ts": time.time(), "items": waiting} if waiting else None)
    # Tell the owner when the login breaks and when it returns. Telegram does not need the
    # Claude login, so this works precisely when everything else has stopped.
    from agent.core.auth_watch import AuthWatch
    login_watch = AuthWatch(journal.conn, telegram.send_to_owner)
    brain.on_auth_change = login_watch

    def status_extra() -> str:
        tokens, cost = journal.tokens_today()
        pending = len(broker.pending())
        feed_new = journal.conn.execute(
            "SELECT COUNT(*) c FROM feed_items WHERE status='new'").fetchone()["c"]
        ideas_open = journal.conn.execute(
            "SELECT COUNT(*) c FROM ideas WHERE status='open'").fetchone()["c"]
        # The X feed stored nothing for weeks while its failure was logged at INFO, so its
        # freshness is shown here, where the owner actually looks.
        import time as _t
        x_last = journal.conn.execute(
            "SELECT value FROM kv WHERE key='x_last_stored_ts'").fetchone()
        x_line = ("X feed: nothing stored yet" if not x_last else
                  f"X feed: last new post {(_t.time() - float(x_last['value'])) / 3600:.0f}h ago")
        return (f"tokens today: ~{tokens} (${cost:.2f})\n"
                f"proactive pings left: {scheduler.proactive_budget_left()}\n"
                f"pending approvals: {pending}\n"
                f"feed queue: {feed_new} new · open ideas: {ideas_open}\n"
                f"{x_line}\n"
                f"{dev_score.summary(journal.conn)}\n"
                f"{critique_mod.record_line(journal.conn)}\n"
                f"{skills_mod.status_line(journal.conn)}\n"
                f"{scheduler.watch.status_line() if scheduler.watch else ''}\n"
                f"drives: {compute_drives(journal, cfg).as_text()}\n"
                f"energy: {compute_energy(journal, cfg).as_text()}\n"
                f"mail: {'on' if cfg.mail_enabled else 'off'}"
                f"{' (AUTH FAILED)' if mail.auth_failed else ''}")

    telegram.status_extra = status_extra
    # One place that tells the owner when a background job fails twice in a row, and when it
    # works again (agent/core/health.py).
    job_watch = health.JobWatch(telegram.send_to_owner)
    scheduler.watch = job_watch

    async def introduce() -> None:
        """First-contact hello (genesis if persona unwritten, else a plain intro). Runs once."""
        if cfg.introduced:
            return
        intro = await genesis.run_introduction(brain, journal, cfg, companion_server)
        if intro:
            await telegram.send_to_owner(intro)
            cfg.introduced = True
            cfg_save(cfg)

    telegram.on_bound = introduce

    # ---- scheduled jobs --------------------------------------------------------
    # What runs by the clock, and when, is agent/core/jobs.py (Jobs).
    jobs = Jobs(brain=brain, journal=journal, cfg=cfg, scheduler=scheduler, mail=mail,
                gatherer=gatherer, periodic=periodic, broker=broker,
                send_to_owner=telegram.send_to_owner, send_card=send_card,
                companion_server=companion_server, login_watch=login_watch)
    jobs.register()

    # ---- start -----------------------------------------------------------------
    started = await telegram.start()
    if started:
        async def close_telegram() -> None:
            await telegram.stop()

        cleanup.append(close_telegram)

        note = journal.conn.execute("SELECT value FROM kv WHERE key=?",
                                    (BOOT_NOTE_KEY,)).fetchone()
        if note is not None:   # e.g. "now running: <merged change>", written before the restart
            with journal.conn:
                journal.conn.execute("DELETE FROM kv WHERE key=?", (BOOT_NOTE_KEY,))
            await telegram.send_to_owner(note["value"])
        for line in found_skills:   # a skill that is on without having gone through me
            await telegram.send_to_owner(line)
        wrong = health.boot_checks(journal.conn)
        if wrong:                   # found at start, said at start, not weeks later
            await telegram.send_to_owner("⚠️ I started, but found this: " + "; ".join(wrong)
                                         + ".")

        # A message of the owner's that never got its answer (the last process stopped while
        # answering it, or was killed with it still waiting): answered once, now.
        owed = chat_handler.unanswered()
        if owed is not None:
            tasks.append(asyncio.create_task(chat_handler.answer_unanswered(*owed),
                                             name="answer-unanswered"))

        # Already-bound-at-boot case (e.g. after a recycle before the intro ever sent):
        # introduce now. The fresh-bind case is handled by telegram.on_bound.
        if cfg.authorized_chat_id is not None and not cfg.introduced:
            tasks.append(asyncio.create_task(introduce(), name="introduce"))

    local_server = LocalServer(chat_handler.on_message)
    try:
        await local_server.start()

        async def close_local_port() -> None:
            await local_server.stop()

        cleanup.append(close_local_port)
    except OSError as e:
        LOG.warning("local CLI server not started: %s", e)

    async def stop_jobs() -> None:
        await scheduler.cancel_running()

    async def close_database() -> None:
        journal.conn.close()

    cleanup.append(stop_jobs)
    cleanup.append(close_database)       # last: every other step may still write

    tasks.append(asyncio.create_task(scheduler.run(stop_event), name="scheduler"))

    if cfg.autonomy_enabled:
        attention = Attention(brain, journal, cfg, companion_server, scheduler,
                              telegram.send_to_owner, capability_requests)
        attention_holder["attention"] = attention
        tasks.append(asyncio.create_task(attention.run(stop_event), name="attention"))
    LOG.info("phase 5 components mounted (telegram=%s mail=%s genesis_pending=%s jobs=%d "
             "executors=%s)", started, cfg.mail_enabled, genesis.genesis_pending(),
             len(scheduler.jobs), sorted(actions.table()))
