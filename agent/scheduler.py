"""The companion's clock: scheduled wakings, sleep-gap detection, proactivity budget.

Pure Python — the scheduler itself never wakes the brain; it only calls the job
coroutines components registered. This machine is a laptop that sleeps: on every tick
we compare monotonic vs wall-clock drift, and a gap (sleep/hibernate) triggers catch-up
logic instead of silently missed jobs.
"""
from __future__ import annotations

import asyncio
import datetime as dt
import time
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from typing import Any

import psutil

from agent.common import lifecycle
from agent.common.atomic import read_json, atomic_write_json
from agent.common.config import CompanionConfig
from agent.common.lifecycle import RunState
from agent.common.logging_setup import get_logger
from agent.common import paths

LOG = get_logger("companion.scheduler", "agent.log")

TICK_SECONDS = 30
SLEEP_GAP_THRESHOLD = 120  # wall-vs-monotonic drift that counts as a sleep gap
SKIP_RETRY_SECONDS = 1800  # a skipped recurring job retries soon, not next occurrence
PROACTIVE_FILE = paths.STATE_DIR / "proactive_count.json"

JobFn = Callable[[], Awaitable[None]]


@dataclass
class Job:
    name: str
    fn: JobFn
    discretionary: bool = True     # skipped while paused / yield mode
    user_facing: bool = False      # additionally skipped in quiet hours (it contacts the owner)
    catch_up: bool = False         # run once after a sleep gap if missed
    promised: bool = False         # owed to the owner: yield mode does not put it off
    next_due: float = 0.0
    interval: float | None = None  # seconds; None for daily jobs
    daily_at: tuple[int, int] | None = None  # (hour, minute)
    running: bool = False
    last_run: float = 0.0

    def reschedule(self, now: float) -> None:
        if self.interval is not None:
            self.next_due = now + self.interval
        elif self.daily_at is not None:
            # Counted from `now` itself (the clock was read a second time here, which could
            # be the other side of midnight). On the night the clocks go back an hour
            # happens twice: both of its readings are tried before the job moves to
            # tomorrow, or a job set inside that hour lost a day (review S-13).
            target = dt.datetime.fromtimestamp(now).replace(
                hour=self.daily_at[0], minute=self.daily_at[1], second=0, microsecond=0)
            today = [moment for moment in (target.replace(fold=0).timestamp(),
                                           target.replace(fold=1).timestamp()) if moment > now]
            self.next_due = min(today) if today else (
                target + dt.timedelta(days=1)).replace(fold=0).timestamp()


CPU_BUSY_PERCENT = 8.0      # summed across foreign claude processes
CPU_SAMPLE_SECONDS = 0.4


def interactive_claude_running(own_pid: int) -> bool:
    """True only when a claude.exe outside our tree is ACTIVELY WORKING.

    Mere existence is not enough: Claude Desktop sits resident all day, and treating its
    idle process as "the owner is busy" caged the agent for 8+ hours straight (every tick
    logged 'deferring, the owner is using Claude interactively' and nothing autonomous ever
    ran). So we sample CPU briefly and yield only to a process actually burning cycles.
    """
    try:
        # ONE pass over the process table: iterating twice cost ~7s on this machine, and
        # this runs on the event loop, which would stall the Telegram interface.
        procs = [(p.info["pid"], p.info["ppid"], (p.info["name"] or "").lower(), p)
                 for p in psutil.process_iter(["pid", "ppid", "name"])]
        # Everything that descends from this process, however deep (a CLI started through
        # a launcher and a shell sits three levels down and used to count as the owner's).
        ours: set[int] = {own_pid}
        grew = True
        while grew:
            more = {pid for pid, ppid, _n, _p in procs if ppid in ours and pid not in ours}
            grew = bool(more)
            ours |= more
        candidates = [p for pid, _ppid, name, p in procs
                      if name == "claude.exe" and pid not in ours]
        if not candidates:
            return False
        for proc in candidates:          # prime the counters
            try:
                proc.cpu_percent(None)
            except psutil.Error:
                pass
        time.sleep(CPU_SAMPLE_SECONDS)
        busy = 0.0
        for proc in candidates:
            try:
                busy += proc.cpu_percent(None)
            except psutil.Error:
                pass
        return busy >= CPU_BUSY_PERCENT
    except psutil.Error:
        return False


class Scheduler:
    def __init__(self, cfg: CompanionConfig) -> None:
        self.cfg = cfg
        self.jobs: list[Job] = []
        self._own_pid = psutil.Process().pid
        self._running_tasks: set[asyncio.Task] = set()  # strong refs: the loop only weakly holds tasks
        # Whether the owner is working with Claude, looked up ONCE per tick in a worker thread
        # (the look takes seconds and used to run on the main loop, once per due job).
        self._claude_busy: bool | None = None
        # Told every job's result (agent/core/health.JobWatch); None in tests.
        self.watch: Any = None

    # ------------------------------------------------------------ registration
    def add_daily(self, name: str, hour: int, minute: int, fn: JobFn, *,
                  discretionary: bool = True, user_facing: bool = False,
                  catch_up: bool = False) -> None:
        job = Job(name=name, fn=fn, discretionary=discretionary, user_facing=user_facing,
                  catch_up=catch_up, daily_at=(hour, minute))
        job.reschedule(time.time())
        self.jobs.append(job)

    def add_interval(self, name: str, seconds: float, fn: JobFn, *,
                     discretionary: bool = True, user_facing: bool = False) -> None:
        job = Job(name=name, fn=fn, discretionary=discretionary, user_facing=user_facing,
                  interval=seconds)
        job.next_due = time.time() + seconds
        self.jobs.append(job)

    def schedule_once(self, name: str, delay_seconds: float, fn: JobFn,
                      user_facing: bool = True, promised: bool = False) -> bool:
        """Agent-settable one-shot wakeup (self-initiated future thought).

        Refuses (returns False) if a one-shot of the same name is already pending —
        caps the number of queued self-initiated wakeups at one.
        """
        full = f"once:{name}"
        if any(j.name == full for j in self.jobs):
            return False
        # user_facing=False: it may run in quiet hours (it must then hold its messages).
        # promised=True: the owner was told it would come. It still waits while Fred is paused,
        # but not because the owner is working with Claude: he is very likely to be, having just
        # asked for it, and each wait was half an hour with no limit to how many.
        job = Job(name=full, fn=fn, discretionary=True, user_facing=user_facing,
                  promised=promised)
        job.next_due = time.time() + max(60.0, delay_seconds)
        self.jobs.append(job)
        return True

    def cancel_once(self, name: str) -> bool:
        """Drop a pending one-shot job. True when there was one."""
        full = f"once:{name}"
        before = len(self.jobs)
        self.jobs = [j for j in self.jobs if not (j.name == full and not j.running)]
        return len(self.jobs) != before

    # ------------------------------------------------------------ gating rules
    def in_quiet_hours(self) -> bool:
        start, end = self.cfg.quiet_hours
        hour = dt.datetime.now().hour
        return start <= hour < end if start <= end else (hour >= start or hour < end)

    def proactive_budget_left(self) -> int:
        data = read_json(PROACTIVE_FILE, default={}) or {}
        today = dt.date.today().isoformat()
        count = data.get("count", 0) if data.get("date") == today else 0
        return max(0, self.cfg.proactive_pings_per_day - count)

    def spend_proactive(self) -> None:
        data = read_json(PROACTIVE_FILE, default={}) or {}
        today = dt.date.today().isoformat()
        count = data.get("count", 0) if data.get("date") == today else 0
        atomic_write_json(PROACTIVE_FILE, {"date": today, "count": count + 1})

    def try_spend_proactive(self) -> bool:
        """Take one of today's proactive messages if one is left. Checked and taken in one
        step, so two jobs that finish together cannot both send the last one."""
        if self.proactive_budget_left() <= 0:
            return False
        self.spend_proactive()
        return True

    def _skip_reason(self, job: Job) -> str | None:
        if job.discretionary and lifecycle.get_state() is RunState.PAUSED:
            return "paused"
        if job.user_facing and self.in_quiet_hours():
            return "quiet-hours"
        if job.discretionary and not job.promised and self.cfg.yield_mode:
            busy = self._claude_busy
            if busy is None:                       # outside the run loop (a test): look now
                busy = interactive_claude_running(self._own_pid)
            if busy:
                return "yield-mode"
        return None

    # ------------------------------------------------------------------- loop
    async def run(self, stop_event: asyncio.Event) -> None:
        last_wall = time.time()
        LOG.info("scheduler up: %s", [j.name for j in self.jobs])
        while not stop_event.is_set():
            await asyncio.sleep(TICK_SECONDS)
            if stop_event.is_set():
                break       # a job started now would be cut off by the shutdown, after a
                            # one-shot had already been taken off the list of what waits
            now_wall = time.time()
            # How much longer than one tick did the wall clock move? Until 2026-12-02 this
            # compared the wall clock with the monotonic clock, and on Windows BOTH keep
            # running while the PC sleeps: the gap was always zero and the catch-up never
            # ran ("sleep gap detected" is in no log file of Fred's).
            gap = (now_wall - last_wall) - TICK_SECONDS
            if gap > SLEEP_GAP_THRESHOLD:
                LOG.warning("sleep gap detected: ~%.0fs — running catch-up", gap)
                self._handle_sleep_gap(now_wall)
            last_wall = now_wall

            due = [j for j in self.jobs if not j.running and now_wall >= j.next_due]
            self._claude_busy = None
            if self.cfg.yield_mode and any(j.discretionary and not j.promised for j in due):
                self._claude_busy = await asyncio.to_thread(interactive_claude_running,
                                                            self._own_pid)
                if stop_event.is_set():
                    break
            for job in due:
                if job.running or job not in self.jobs:
                    continue
                skip = self._skip_reason(job)
                one_shot = job.name.startswith("once:")
                if skip:
                    # Retry soon instead of forfeiting the whole occurrence — a single
                    # yield/pause instant at the due tick must not cancel a daily job
                    # (e.g. nightly consolidation, which also owns the DB backup) for a day.
                    # (a job that runs every few minutes is not put off longer than that)
                    retry = min(SKIP_RETRY_SECONDS, job.interval or SKIP_RETRY_SECONDS)
                    LOG.info("skipping %s (%s) — retry in %ds", job.name, skip, retry)
                    job.next_due = now_wall + retry
                    continue
                if one_shot:
                    self.jobs.remove(job)
                else:
                    job.reschedule(now_wall)
                job.running = True
                task = asyncio.create_task(self._run_job(job), name=f"job-{job.name}")
                self._running_tasks.add(task)
                task.add_done_callback(self._running_tasks.discard)
        LOG.info("scheduler down")

    def _handle_sleep_gap(self, now_wall: float) -> None:
        """After resume: reschedule everything sanely; catch-up jobs run once soon."""
        for job in self.jobs:
            if job.next_due < now_wall:  # was missed during sleep
                if job.catch_up or job.name.startswith("once:"):
                    # shortly after resume, not at once: the network needs a moment. A
                    # one-shot (a promised waking, a reading session) is never dropped.
                    job.next_due = now_wall + 120
                    LOG.info("catch-up queued: %s", job.name)
                else:
                    job.reschedule(now_wall)

    async def cancel_running(self) -> None:
        """At shutdown: stop the jobs that are still running and wait until they are gone,
        so nothing writes to the database after it is closed."""
        running = [t for t in self._running_tasks if not t.done()]
        for task in running:
            task.cancel()
        if running:
            await asyncio.gather(*running, return_exceptions=True)
            LOG.info("stopped %d running job(s) at shutdown", len(running))

    async def _run_job(self, job: Job) -> None:
        try:
            LOG.info("job start: %s", job.name)
            await job.fn()
            job.last_run = time.time()
            LOG.info("job done: %s", job.name)
            if self.watch is not None:
                await self.watch.worked(job.name)
        except Exception as e:  # noqa: BLE001 - one job failing must never kill the scheduler
            LOG.exception("job failed: %s", job.name)
            if self.watch is not None:
                # The second failure in a row reaches the owner (core/health.py). The job that
                # settles bets failed 487 times in a row in this very place, seen by nobody.
                await self.watch.failed(job.name, e)
        finally:
            job.running = False
