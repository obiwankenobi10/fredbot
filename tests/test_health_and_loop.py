"""A job that fails twice is told to the owner; the main loop is not held up; the scheduler
notices that the PC slept (Gemini review CD-05, C-12, S-01, S-05, S-07, S-08, S-12, P-14).
"""
from __future__ import annotations

import asyncio
import sys
import threading
import time
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pytest

from agent import scheduler as scheduler_mod
from agent.common.config import CompanionConfig
from agent.core import companion_tools, health
from agent.memory import db as db_mod
from agent.scheduler import Job, Scheduler


def _scheduler(monkeypatch, tmp_path, **cfg) -> Scheduler:
    monkeypatch.setattr(scheduler_mod, "PROACTIVE_FILE", tmp_path / "proactive.json")
    return Scheduler(CompanionConfig(**cfg))


# ------------------------------------------------------------------ CD-05: the job watch
def test_the_second_failure_in_a_row_is_told_once_and_so_is_the_recovery():
    sent: list[str] = []

    async def send(text: str) -> bool:
        sent.append(text)
        return True

    async def scenario():
        watch = health.JobWatch(send)
        await watch.failed("resolve-bets", RuntimeError("database is locked"))
        assert sent == [], "one failure says nothing"
        await watch.failed("resolve-bets", RuntimeError("database is locked"))
        await watch.failed("resolve-bets", RuntimeError("database is locked"))
        await watch.failed("gather-feeds", OSError("no network"))
        assert len(sent) == 1 and "resolve-bets" in sent[0] and "RuntimeError" in sent[0]
        assert "resolve-bets (3 in a row" in watch.status_line()
        await watch.worked("gather-feeds")                 # failed once: no message either way
        await watch.worked("resolve-bets")
        assert len(sent) == 2 and "works again" in sent[1]
        assert watch.status_line() == "background jobs: all working"
        await watch.worked("resolve-bets")
        assert len(sent) == 2

    asyncio.run(scenario())


def test_the_scheduler_reports_every_job_result_to_the_watch(monkeypatch, tmp_path):
    seen: list[tuple[str, str]] = []

    class Watch:
        async def failed(self, name, error):
            seen.append((name, f"failed {type(error).__name__}"))

        async def worked(self, name):
            seen.append((name, "worked"))

    async def good():
        return None

    async def bad():
        raise ValueError("boom")

    async def scenario():
        s = _scheduler(monkeypatch, tmp_path)
        s.watch = Watch()
        await s._run_job(Job(name="good-job", fn=good))
        await s._run_job(Job(name="bad-job", fn=bad))

    asyncio.run(scenario())
    assert seen == [("good-job", "worked"), ("bad-job", "failed ValueError")]


def test_an_alert_that_cannot_be_sent_does_not_break_the_job_loop():
    async def send(text: str):
        raise RuntimeError("telegram is on fire")

    async def scenario():
        watch = health.JobWatch(send)
        await watch.failed("x", ValueError("a"))
        await watch.failed("x", ValueError("a"))           # must not raise

    asyncio.run(scenario())


def test_boot_checks_name_what_is_wrong_in_plain_words(tmp_path, monkeypatch):
    conn = db_mod.connect(tmp_path / "h.sqlite")
    try:
        from agent.common import paths
        from agent.core import capabilities, file_readers
        monkeypatch.setattr(paths, "GUARD_MANIFEST", tmp_path / "no-manifest.json")
        monkeypatch.setattr(capabilities, "load_server_specs", lambda: {})
        monkeypatch.setattr(file_readers, "TABLE_PYTHONS", (tmp_path / "no-python.exe",))
        problems = health.boot_checks(conn)
        assert len(problems) == 3
        assert any("protected files" in p for p in problems)
        assert any("tool servers" in p for p in problems)
        assert any("table files" in p for p in problems)
        manifest = tmp_path / "manifest.json"
        manifest.write_text('{"%s": "x"}' % str(tmp_path / "h.sqlite").replace("\\", "/"),
                            encoding="utf-8")
        monkeypatch.setattr(paths, "GUARD_MANIFEST", manifest)
        monkeypatch.setattr(capabilities, "load_server_specs", lambda: {"searxng": {}})
        monkeypatch.setattr(file_readers, "TABLE_PYTHONS", (Path(sys.executable),))
        assert health.boot_checks(conn) == []
    finally:
        conn.close()


# ------------------------------------------------------------------ S-08: the last message
def test_the_last_proactive_message_of_the_day_is_taken_once(monkeypatch, tmp_path):
    s = _scheduler(monkeypatch, tmp_path, proactive_pings_per_day=1)
    assert s.try_spend_proactive() is True
    assert s.try_spend_proactive() is False and s.proactive_budget_left() == 0


# ------------------------------------------------------------------ the loop is not held up
def test_the_look_for_owners_claude_runs_once_a_tick_and_off_the_main_loop(monkeypatch, tmp_path):
    looks: list[int] = []
    main_thread = threading.get_ident()

    def looking(own_pid: int) -> bool:
        looks.append(threading.get_ident())
        return True

    monkeypatch.setattr(scheduler_mod, "interactive_claude_running", looking)
    monkeypatch.setattr(scheduler_mod, "TICK_SECONDS", 0.01)
    ran: list[str] = []

    async def scenario():
        s = _scheduler(monkeypatch, tmp_path, yield_mode=True)
        stop = asyncio.Event()

        def job(name: str, **kw):
            async def fn():
                ran.append(name)
                stop.set()
            j = Job(name=name, fn=fn, **kw)
            j.next_due = 0.0
            s.jobs.append(j)

        for n in range(3):
            job(f"own-{n}", discretionary=True, interval=3600.0)
        job("once:promise-1", discretionary=True, promised=True)
        await asyncio.wait_for(s.run(stop), 5)
        await asyncio.sleep(0.05)

    asyncio.run(scenario())
    assert ran == ["once:promise-1"], "the owner is busy: his own work waits, a promise does not"
    assert len(looks) == 1 and looks[0] != main_thread


def test_a_job_that_runs_every_few_minutes_is_not_put_off_for_half_an_hour(monkeypatch, tmp_path):
    monkeypatch.setattr(scheduler_mod, "interactive_claude_running", lambda pid: True)
    monkeypatch.setattr(scheduler_mod, "TICK_SECONDS", 0.01)

    async def scenario():
        s = _scheduler(monkeypatch, tmp_path, yield_mode=True)
        stop = asyncio.Event()

        async def fn():
            return None

        quick = Job(name="quick", fn=fn, discretionary=True, interval=300.0)
        slow = Job(name="slow", fn=fn, discretionary=True, interval=7200.0)
        s.jobs += [quick, slow]
        task = asyncio.create_task(s.run(stop))
        await asyncio.sleep(0.1)
        stop.set()
        await task
        return quick.next_due - time.time(), slow.next_due - time.time()

    quick_wait, slow_wait = asyncio.run(scenario())
    assert 250 < quick_wait <= 300 and 1700 < slow_wait <= 1800


def test_fred_does_not_take_his_own_deep_processes_for_owners(monkeypatch):
    def proc(pid, ppid, name, cpu):
        return SimpleNamespace(info={"pid": pid, "ppid": ppid, "name": name},
                               cpu_percent=lambda interval=None: cpu)

    table = [proc(10, 1, "pythonw.exe", 0), proc(11, 10, "cmd.exe", 0),
             proc(12, 11, "node.exe", 0), proc(13, 12, "claude.exe", 90.0)]
    monkeypatch.setattr(scheduler_mod.psutil, "process_iter", lambda attrs: table)
    monkeypatch.setattr(scheduler_mod.time, "sleep", lambda s: None)
    assert scheduler_mod.interactive_claude_running(10) is False
    table.append(proc(99, 1, "claude.exe", 90.0))          # the owner's own session, working
    assert scheduler_mod.interactive_claude_running(10) is True


# ------------------------------------------------------------------ S-01, S-05: sleep
def test_the_scheduler_notices_that_the_pc_slept(monkeypatch, tmp_path):
    """Both of Windows' clocks keep running during sleep, so the old comparison of the
    two never fired. Now: did the wall clock move much more than one tick?"""
    monkeypatch.setattr(scheduler_mod, "TICK_SECONDS", 0.01)
    noticed: list[float] = []
    clock = {"now": 1_000_000.0}
    monkeypatch.setattr(scheduler_mod.time, "time", lambda: clock["now"])

    async def scenario():
        s = _scheduler(monkeypatch, tmp_path)
        monkeypatch.setattr(s, "_handle_sleep_gap", noticed.append)
        stop = asyncio.Event()
        task = asyncio.create_task(s.run(stop))
        await asyncio.sleep(0.05)                          # ordinary ticks: no gap
        assert noticed == []
        clock["now"] += 8 * 3600                           # the PC slept eight hours
        await asyncio.sleep(0.05)
        stop.set()
        await task

    asyncio.run(scenario())
    assert len(noticed) == 1


def test_work_missed_during_sleep_runs_shortly_after_waking_and_none_is_dropped(monkeypatch, tmp_path):
    s = _scheduler(monkeypatch, tmp_path)

    async def fn():
        return None

    now = time.time()
    daily = Job(name="consolidation", fn=fn, catch_up=True, daily_at=(3, 0))
    promise = Job(name="once:promise-1", fn=fn, promised=True)
    feeds = Job(name="gather-feeds", fn=fn, interval=3600.0)
    for job in (daily, promise, feeds):
        job.next_due = now - 5000
        s.jobs.append(job)
    s._handle_sleep_gap(now)
    assert daily.next_due == pytest.approx(now + 120) and promise.next_due == pytest.approx(now + 120)
    assert feeds.next_due == pytest.approx(now + 3600)


# ------------------------------------------------------------------ CD-04: numbers a tool is given
@pytest.mark.parametrize("given, expected", [
    (15, 15.0), ("20", 20.0), (None, 60.0), ("soon", 60.0), (float("nan"), 60.0),
    (float("inf"), 60.0), (-5, 1.0), (10**12, 1000.0),
])
def test_a_number_given_to_a_tool_is_held_between_its_bounds(given, expected):
    assert companion_tools._number({"minutes": given}, "minutes", 60.0, 1.0, 1000.0) == expected
    assert companion_tools._number({}, "minutes", 60.0, 1.0, 1000.0) == 60.0


# ------------------------------------------------------------------ P-14, the night backup
def test_the_mail_connection_has_a_time_limit():
    from agent.senses import mail
    assert 0 < mail.IMAP_TIMEOUT <= 60 and mail.IMAP_TIMEOUT < mail.POLL_TIMEOUT


def test_the_night_backup_works_from_another_thread(tmp_path, monkeypatch):
    from agent.common import paths
    monkeypatch.setattr(paths, "DB_FILE", tmp_path / "live.sqlite")
    monkeypatch.setattr(paths, "BACKUPS_DIR", tmp_path / "backups")
    live = db_mod.connect()
    live.execute("INSERT INTO kv(key, value) VALUES ('k', 'v')")
    live.commit()
    made = asyncio.run(asyncio.to_thread(db_mod.backup))    # its own connection
    live.close()
    copy = db_mod.connect(made)
    try:
        assert copy.execute("SELECT value FROM kv WHERE key='k'").fetchone()[0] == "v"
    finally:
        copy.close()


# ------------------------------------------------------------------ S-13: a daily job's next time
def test_a_daily_job_is_due_today_if_its_time_is_still_ahead_else_tomorrow():
    import datetime as dt

    from agent.scheduler import Job
    noon = dt.datetime(2026, 6, 15, 12, 0).timestamp()         # a day far from any clock change

    async def nothing() -> None:
        return None
    job = Job("brief", nothing, daily_at=(13, 30))
    job.reschedule(noon)
    assert dt.datetime.fromtimestamp(job.next_due) == dt.datetime(2026, 6, 15, 13, 30)
    job = Job("night", nothing, daily_at=(3, 0))
    job.reschedule(noon)
    assert dt.datetime.fromtimestamp(job.next_due) == dt.datetime(2026, 6, 16, 3, 0)
    job = Job("exact", nothing, daily_at=(12, 0))
    job.reschedule(noon)                                       # its own minute counts as past
    assert dt.datetime.fromtimestamp(job.next_due) == dt.datetime(2026, 6, 16, 12, 0)
