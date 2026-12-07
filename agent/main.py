"""Companion agent entry point.

Spawned by supervisor.py as `.venv\\Scripts\\pythonw.exe -m agent.main` with cwd=companion.
Phase 1: heartbeat + lifecycle skeleton. Later phases mount the Telegram interface,
scheduler, brain, senses, and self-improvement onto this loop.
"""
from __future__ import annotations

import asyncio
import logging
import os
import sys
from collections.abc import Awaitable, Callable

from agent.common import lifecycle, paths
from agent.common.config import load as load_config
from agent.common.lifecycle import RunState
from agent.common.logging_setup import get_logger, install_excepthook

LOG = get_logger("companion.agent", "agent.log")

# The supervisor waits 15 seconds for a stop (GRACEFUL_STOP_TIMEOUT) and then kills the
# process tree. Each closing step gets this long, so all of them fit inside that.
CLEANUP_STEP_SECONDS = 4.0
Cleanup = Callable[[], Awaitable[None]]


def _asyncio_exception_handler(loop: asyncio.AbstractEventLoop, context: dict) -> None:
    LOG.error("asyncio exception: %s", context.get("message"), exc_info=context.get("exception"))


async def heartbeat_and_lifecycle(stop_event: asyncio.Event, interval: int) -> None:
    """Touch the heartbeat and watch the stop contract + control file."""
    beat_due = 0.0
    while not stop_event.is_set():
        now = asyncio.get_running_loop().time()
        if now >= beat_due:
            lifecycle.touch_heartbeat()
            beat_due = now + interval
        # paused keeps this process alive (components self-quiesce); only stopped exits.
        if lifecycle.stop_requested() or lifecycle.get_state() is RunState.STOPPED:
            LOG.info("stop requested (control=%s state=%s) — shutting down",
                     lifecycle.stop_requested(), lifecycle.get_state())
            stop_event.set()
            break
        await asyncio.sleep(2)


async def run() -> int:
    # This machine sets CLAUDE_CODE_BYPASS_ALL_PERMISSIONS=1 user-wide (Desktop app fix).
    # The companion's spawned CLI must NEVER inherit it — it would neuter the approval
    # gate silently. Strip it before anything can spawn a child.
    from agent.common import dotenv
    dotenv.load()   # the model connection and FRED_* settings, before anything starts a child
    os.environ.pop("CLAUDE_CODE_BYPASS_ALL_PERMISSIONS", None)
    paths.ensure_dirs()
    install_excepthook(LOG)
    loop = asyncio.get_running_loop()
    loop.set_exception_handler(_asyncio_exception_handler)

    mutex = lifecycle.acquire_single_instance("CompanionAgent")
    if mutex is None:
        LOG.warning("another agent instance is running — exiting")
        return 1

    cfg = load_config()
    LOG.info("agent up pid=%s chat model=%s effort=%s, own wakings model=%s effort=%s",
             os.getpid(), cfg.chat_model_id, cfg.chat_reasoning_effort, cfg.model_id,
             cfg.reasoning_effort)
    lifecycle.touch_heartbeat()

    stop_event = asyncio.Event()
    tasks: list[asyncio.Task] = [
        asyncio.create_task(heartbeat_and_lifecycle(stop_event, cfg.heartbeat_seconds), name="heartbeat"),
    ]
    cleanup: list[Cleanup] = []

    # --- later phases mount here: telegram, scheduler, senses, brain -------------
    from agent.runtime import mount_components  # deferred import: keeps Phase 1 minimal
    try:
        await mount_components(stop_event, tasks, cfg, cleanup)
    except Exception:  # noqa: BLE001 - a component failure must not kill the heartbeat
        LOG.exception("component mount failed — running bare lifecycle only")
    # -----------------------------------------------------------------------------

    await stop_event.wait()
    await shut_down(tasks, cleanup)
    LOG.info("agent down (clean)")
    return 0


async def shut_down(tasks: list[asyncio.Task], cleanup: list[Cleanup]) -> None:
    """Stop the background tasks, then run every closing step to its end.

    Until 2026-12-02 the closing steps (close Telegram, close the local port) were
    themselves background tasks that waited for the stop signal, and this function
    cancelled every task the moment the signal came: they were cancelled before they ran.
    Telegram was never closed properly (one error in the log at every stop, and the next
    process could meet the old connection), and the database was never closed. Now the
    steps are a list of their own. Each runs after the tasks are gone, with a time limit,
    and one that fails or takes too long does not stop the next.
    """
    for task in tasks:
        task.cancel()
    await asyncio.gather(*tasks, return_exceptions=True)
    for step in cleanup:
        name = getattr(step, "__name__", "step")
        try:
            await asyncio.wait_for(step(), CLEANUP_STEP_SECONDS)
        except TimeoutError:
            LOG.warning("closing step %s took more than %.0fs; going on", name,
                        CLEANUP_STEP_SECONDS)
        except Exception:  # noqa: BLE001 - one step failing must not skip the others
            LOG.exception("closing step %s failed", name)


def main() -> int:
    try:
        return asyncio.run(run())
    except KeyboardInterrupt:
        return 0
    except Exception:  # noqa: BLE001 - last-resort logging; pythonw has no console
        LOG.exception("fatal error in agent main")
        return 1


if __name__ == "__main__":
    sys.exit(main())
