"""Yield mode must be a courtesy, never a cage.

Regression: Claude Desktop stays resident all day, so a mere-existence check made every
attention tick defer for 8+ hours and no autonomous waking ever ran.
"""
from __future__ import annotations

import ast
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

ROOT = Path(__file__).resolve().parents[1]
ATTENTION_SRC = (ROOT / "agent" / "core" / "attention.py").read_text(encoding="utf-8")
SCHEDULER_SRC = (ROOT / "agent" / "scheduler.py").read_text(encoding="utf-8")
RUNTIME_SRC = (ROOT / "agent" / "runtime.py").read_text(encoding="utf-8")


def test_yield_detection_measures_activity_not_existence():
    """An idle-but-open Claude must not count as 'the owner is working'."""
    assert "cpu_percent" in SCHEDULER_SRC, (
        "yield detection still triggers on a merely-running claude.exe")
    from agent.scheduler import CPU_BUSY_PERCENT
    assert CPU_BUSY_PERCENT > 0


def test_attention_yield_is_bounded():
    from agent.core.attention import MAX_YIELD_DEFERRALS
    assert 0 < MAX_YIELD_DEFERRALS <= 24, "yield ceiling missing or absurdly high"
    assert "_yield_deferrals" in ATTENTION_SRC
    assert "acting anyway" in ATTENTION_SRC, "no escape from indefinite deferral"


def test_yield_counter_resets_after_acting():
    """Otherwise the ceiling is hit once and yield is disabled forever after."""
    assert "self._yield_deferrals = 0" in ATTENTION_SRC


def test_consolidation_is_not_yieldable():
    """Nightly housekeeping (DB backup + decay) must run even while the owner works."""
    jobs_src = (Path(__file__).resolve().parents[1] / "agent" / "core" / "jobs.py").read_text(
        encoding="utf-8")                 # the jobs left runtime.py on 2026-12-02
    tree = ast.parse(jobs_src)
    for node in ast.walk(tree):
        if (isinstance(node, ast.Call) and getattr(node.func, "attr", "") == "add_daily"
                and node.args and isinstance(node.args[0], ast.Constant)
                and node.args[0].value == "consolidation"):
            kw = {k.arg: k.value for k in node.keywords}
            assert isinstance(kw["discretionary"], ast.Constant)
            assert kw["discretionary"].value is False, (
                "consolidation is discretionary — yield mode will keep skipping it forever")
            return
    raise AssertionError("consolidation job not found in agent/core/jobs.py")


def test_user_facing_jobs_still_respect_quiet_hours():
    """Loosening yield must not have loosened the do-not-disturb rule."""
    from agent.common.config import CompanionConfig
    from agent.scheduler import Job, Scheduler

    async def noop() -> None:
        pass

    s = Scheduler(CompanionConfig(quiet_hours=(0, 24), yield_mode=False))
    assert s._skip_reason(Job(name="x", fn=noop, user_facing=True)) == "quiet-hours"
