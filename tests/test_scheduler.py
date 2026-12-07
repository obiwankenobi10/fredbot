"""Offline tests: scheduler gating, budgets, wiring imports."""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from agent.common.config import CompanionConfig
from agent.scheduler import Job, Scheduler


def _cfg(**kw) -> CompanionConfig:
    return CompanionConfig(**kw)


def test_quiet_hours_window():
    s = Scheduler(_cfg(quiet_hours=(0, 24)))
    assert s.in_quiet_hours()
    s2 = Scheduler(_cfg(quiet_hours=(3, 3)))
    assert not s2.in_quiet_hours()


def test_skip_reasons_respect_flags(monkeypatch):
    s = Scheduler(_cfg(quiet_hours=(0, 24), yield_mode=False))  # always quiet

    async def noop() -> None:
        pass

    internal = Job(name="consolidation", fn=noop, discretionary=True, user_facing=False)
    facing = Job(name="research", fn=noop, discretionary=True, user_facing=True)
    assert s._skip_reason(internal) is None       # quiet hours must NOT block internal work
    assert s._skip_reason(facing) == "quiet-hours"


def test_proactive_budget(tmp_path, monkeypatch):
    import agent.scheduler as sched_mod
    monkeypatch.setattr(sched_mod, "PROACTIVE_FILE", tmp_path / "p.json")
    s = Scheduler(_cfg(proactive_pings_per_day=2))
    assert s.proactive_budget_left() == 2
    s.spend_proactive()
    s.spend_proactive()
    assert s.proactive_budget_left() == 0


def test_daily_reschedule_future():
    import time

    async def noop() -> None:
        pass

    j = Job(name="x", fn=noop, daily_at=(3, 0))
    j.reschedule(time.time())
    assert j.next_due > time.time()


def test_runtime_imports():
    import agent.runtime  # noqa: F401  (wiring errors surface here)
    import agent.senses.brief  # noqa: F401
    import agent.senses.mail  # noqa: F401
    import agent.senses.research  # noqa: F401
    import agent.memory.consolidation  # noqa: F401
