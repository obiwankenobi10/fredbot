"""A clean stop, and the supervisor's own handles (Gemini review C-04, C-16, T-03; 2026-12-02).

Nothing tested the stop sequence or the supervisor until now. The stop sequence cancelled
its own closing steps before they ran (one error in the log at every stop of Fred), and the
supervisor read the wrong error after creating its mutex and obeyed a restart request
that was older than the agent it had just started.
"""
from __future__ import annotations

import asyncio
import ctypes
import logging
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import pytest

# The supervisor makes its own log file handler when it is imported, unless its logger
# already has one: give it a silent one first, so this suite never touches the real log.
logging.getLogger("companion.supervisor").addHandler(logging.NullHandler())
import supervisor  # noqa: E402

from agent import main as main_mod  # noqa: E402
from agent.common import lifecycle  # noqa: E402
from agent.common.config import CompanionConfig  # noqa: E402
from agent.scheduler import Scheduler  # noqa: E402


# ------------------------------------------------------------------ C-04: the stop
def test_closing_steps_run_to_their_end_after_the_tasks_are_stopped():
    order: list[str] = []

    async def scenario():
        stop = asyncio.Event()

        async def background():
            try:
                await stop.wait()
                await asyncio.sleep(3600)
            except asyncio.CancelledError:
                order.append("task cancelled")
                raise

        async def close_telegram():
            await asyncio.sleep(0.01)              # a real close awaits the network
            order.append("telegram closed")

        async def close_database():
            order.append("database closed")

        task = asyncio.create_task(background())
        await asyncio.sleep(0)
        stop.set()
        await main_mod.shut_down([task], [close_telegram, close_database])
        return task

    task = asyncio.run(scenario())
    assert task.cancelled()
    assert order == ["task cancelled", "telegram closed", "database closed"]


def test_a_step_that_fails_or_hangs_does_not_skip_the_next(monkeypatch, caplog):
    monkeypatch.setattr(main_mod, "CLEANUP_STEP_SECONDS", 0.05)
    done: list[str] = []

    async def breaks():
        raise RuntimeError("telegram is on fire")

    async def hangs():
        await asyncio.sleep(3600)

    async def close_database():
        done.append("database closed")

    with caplog.at_level("WARNING"):
        asyncio.run(main_mod.shut_down([], [breaks, hangs, close_database]))
    assert done == ["database closed"]
    assert "closing step breaks failed" in caplog.text
    assert "closing step hangs took more than" in caplog.text


def test_running_jobs_are_stopped_and_awaited_at_shutdown():
    async def scenario():
        scheduler = Scheduler(CompanionConfig())
        seen: list[str] = []

        async def long_job():
            try:
                await asyncio.sleep(3600)
            except asyncio.CancelledError:
                seen.append("job cancelled")
                raise

        task = asyncio.create_task(long_job())
        scheduler._running_tasks.add(task)
        await asyncio.sleep(0)
        await scheduler.cancel_running()
        return seen, task.done()

    assert asyncio.run(scenario()) == (["job cancelled"], True)


# ------------------------------------------------------------------ C-16: the handles
def test_the_supervisors_mutex_lets_one_holder_in():
    name = f"CompanionTest-{os.getpid()}-{time.time_ns()}"
    first = supervisor.acquire_mutex(name)
    assert first, "the first holder must get the mutex"
    try:
        assert supervisor.acquire_mutex(name) is None, "a second holder must be refused"
    finally:
        supervisor._kernel32.CloseHandle(first)
    again = supervisor.acquire_mutex(name)        # released: free again
    assert again
    supervisor._kernel32.CloseHandle(again)


def test_the_agents_mutex_lets_one_holder_in():
    name = f"CompanionAgentTest-{os.getpid()}-{time.time_ns()}"
    first = lifecycle.acquire_single_instance(name)
    assert first
    try:
        assert lifecycle.acquire_single_instance(name) is None
    finally:
        lifecycle._kernel32.CloseHandle(first)


def test_handles_are_declared_at_full_width():
    for dll in (supervisor._kernel32, lifecycle._kernel32):
        assert dll.CreateMutexW.restype is ctypes.wintypes.HANDLE
        assert dll.CloseHandle.argtypes == (ctypes.wintypes.HANDLE,)
    assert supervisor._kernel32.AssignProcessToJobObject.argtypes == (
        ctypes.wintypes.HANDLE, ctypes.wintypes.HANDLE)


def test_closing_the_job_takes_the_child_process_with_it():
    """The no-orphans rule, on a real child: this is what a handle cut to 32 bits breaks."""
    job = supervisor.make_kill_on_close_job()
    assert job
    child = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(120)"],
                             creationflags=supervisor.CREATE_NO_WINDOW)
    try:
        assert supervisor._kernel32.AssignProcessToJobObject(job, int(child._handle))
        assert child.poll() is None
        supervisor._kernel32.CloseHandle(job)
        child.wait(timeout=15)
        assert child.returncode is not None
    finally:
        if child.poll() is None:
            child.kill()


# ------------------------------------------------------- C-16: the stale restart request
@pytest.fixture()
def recycle_file(tmp_path, monkeypatch):
    target = tmp_path / "recycle.request"
    monkeypatch.setattr(supervisor, "RECYCLE_FILE", target)
    monkeypatch.setattr(supervisor, "LOG", logging.getLogger("test.supervisor"))
    return target


def test_a_restart_request_older_than_the_agent_is_dropped(recycle_file):
    recycle_file.write_text("heartbeat stale", encoding="utf-8")
    old = time.time() - 120
    os.utime(recycle_file, (old, old))
    assert supervisor.recycle_requested(spawn_time=time.time()) is False
    assert not recycle_file.exists(), "it must not be left to be obeyed later"


def test_a_restart_request_made_while_the_agent_runs_is_obeyed_once(recycle_file):
    spawned = time.time() - 60
    recycle_file.write_text("code change merged", encoding="utf-8")
    assert supervisor.recycle_requested(spawn_time=spawned) is True
    assert not recycle_file.exists()
    assert supervisor.recycle_requested(spawn_time=spawned) is False     # nothing asked


def test_the_running_code_is_the_one_the_guard_holds():
    """After a deliberate change to a protected file the golden copy must be renewed
    (tools/guard_update.py), or the health check puts the old file back within minutes."""
    import hashlib
    import json

    from agent.common import paths
    if not paths.GUARD_MANIFEST.is_file():
        pytest.skip("no guard manifest on this machine")
    manifest = json.loads(paths.GUARD_MANIFEST.read_text(encoding="utf-8"))
    for name in ("supervisor.py", "healthcheck.py"):
        path = ROOT / name
        if str(path) in manifest:
            assert manifest[str(path)] == hashlib.sha256(path.read_bytes()).hexdigest(), (
                f"{name} differs from the guard's copy: run tools/guard_update.py")
