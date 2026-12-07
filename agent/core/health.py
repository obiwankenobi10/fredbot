"""One place that tells the owner when something of Fred's has stopped working.

WHY (Gemini review 2026-12-02, design CD-05): failures were scattered over log lines,
journal notes and a few bespoke alerts, and the big ones went unseen for weeks: the job
that settles Fred's bets crashed 487 times in a row over 25 days, the X feed stored
nothing for weeks, the guard that restores protected files had verified nothing. Each
got its own watchdog afterwards. This is the general form:

- JobWatch: every scheduled job's result passes through it (scheduler._run_job). The
  SECOND failure in a row of one job is told to the owner, once; so is its recovery. A job
  that fails once and works again says nothing.
- boot_checks: a few things that must be true when Fred starts. Whatever is not is told
  to the owner in one message, instead of being found out weeks later.
- status line: what is failing right now, for /status.

No model is involved anywhere here.
"""
from __future__ import annotations

import sqlite3
import time
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from pathlib import Path

from agent.common import paths
from agent.common.logging_setup import get_logger

LOG = get_logger("companion.health", "agent.log")

ALERT_AFTER = 2                 # failures in a row before the owner is told
Send = Callable[[str], Awaitable[object]]


@dataclass
class _Run:
    failures: int = 0
    told: bool = False
    last_error: str = ""
    since: float = 0.0


class JobWatch:
    """Counts each job's failures in a row and tells the owner at the second one."""

    def __init__(self, send: Send | None = None) -> None:
        self.send = send
        self.jobs: dict[str, _Run] = {}

    async def _tell(self, text: str) -> None:
        if self.send is None:
            return
        try:
            await self.send(text)
        except Exception:  # noqa: BLE001 - an alert that fails must not fail the job loop
            LOG.warning("a job alert could not be sent", exc_info=True)

    async def failed(self, name: str, error: BaseException) -> None:
        run = self.jobs.setdefault(name, _Run())
        run.failures += 1
        run.last_error = f"{type(error).__name__}: {error}"[:200]
        run.since = run.since or time.time()
        if run.failures >= ALERT_AFTER and not run.told:
            run.told = True
            LOG.error("job %s has failed %d times in a row: %s", name, run.failures,
                      run.last_error)
            await self._tell(f"⚠️ One of my background jobs has failed {run.failures} times "
                             f"in a row: {name} ({type(error).__name__}). I keep trying and "
                             "will say when it works again. The details are in my log.")

    async def worked(self, name: str) -> None:
        run = self.jobs.get(name)
        if run is None or not run.failures:
            return
        told, count = run.told, run.failures
        self.jobs[name] = _Run()
        if told:
            LOG.info("job %s works again after %d failures", name, count)
            await self._tell(f"✅ My background job {name} works again (it had failed "
                             f"{count} times in a row).")

    def status_line(self) -> str:
        failing = sorted((name, run) for name, run in self.jobs.items() if run.failures)
        if not failing:
            return "background jobs: all working"
        return "background jobs failing: " + "; ".join(
            f"{name} ({run.failures} in a row, {run.last_error[:60]})" for name, run in failing)


def boot_checks(conn: sqlite3.Connection) -> list[str]:
    """Things that must hold when Fred starts. Returns one plain sentence per fault."""
    problems: list[str] = []
    try:
        answer = conn.execute("PRAGMA quick_check").fetchone()
        if not answer or str(answer[0]).lower() != "ok":
            problems.append(f"my database did not pass its check ({str(answer[0])[:80]})")
    except sqlite3.Error as e:
        problems.append(f"my database could not be checked ({type(e).__name__})")
    try:
        import json
        manifest = json.loads(paths.GUARD_MANIFEST.read_text(encoding="utf-8"))
        missing = [Path(p).name for p in manifest if not Path(p).is_file()]
        if not manifest:
            problems.append("the guard of my protected files has an empty list")
        elif missing:
            problems.append("protected files are missing: " + ", ".join(missing[:5]))
    except (OSError, ValueError):
        problems.append("the guard's list of my protected files cannot be read, so nothing "
                        "is checking them")
    try:
        from agent.core import capabilities
        if not capabilities.load_server_specs():
            problems.append("I could not read your list of tool servers, so I have none")
    except Exception as e:  # noqa: BLE001 - a check must never stop the start
        problems.append(f"the list of tool servers could not be read ({type(e).__name__})")
    try:
        from agent.core import file_readers
        file_readers._table_python()
    except Exception:  # noqa: BLE001
        problems.append("the Python that reads table files (parquet, Excel) was not found, "
                        "so read_table works only for databases")
    for problem in problems:
        LOG.error("boot check: %s", problem)
    return problems
