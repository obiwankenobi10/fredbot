"""Budgets must constrain Fred's autonomy, never the owner's conversation."""
from __future__ import annotations

import ast
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pytest

from agent.common.config import CompanionConfig
from agent.core.brain import Brain

ROOT = Path(__file__).resolve().parents[1]
RUNTIME_SRC = (ROOT / "agent" / "runtime.py").read_text(encoding="utf-8")


@pytest.fixture()
def brain(tmp_path, monkeypatch):
    import agent.core.brain as brain_mod
    monkeypatch.setattr(brain_mod, "WAKING_COUNT_FILE", tmp_path / "count.json")
    return Brain(CompanionConfig(daily_waking_budget=2))


@pytest.mark.asyncio
async def test_autonomous_waking_refused_when_budget_spent(brain):
    """The backstop must still stop a runaway autonomous loop."""
    from agent.common.atomic import atomic_write_json
    import agent.core.brain as brain_mod
    import datetime as dt
    atomic_write_json(brain_mod.WAKING_COUNT_FILE,
                      {"date": dt.date.today().isoformat(), "count": 99})
    result = await brain.waking("hi", purpose="explore", gate=None, system_prompt="x")
    assert not result.ok and "budget" in result.error


@pytest.mark.asyncio
async def test_user_initiated_waking_survives_exhausted_budget(brain, monkeypatch):
    """The owner must never get 'budget exhausted' — that inverts who the budget protects.

    Isolates the budget branch: a sentinel raised at the next step proves execution got
    PAST the budget check, without spending a real SDK call.
    """
    from agent.common.atomic import atomic_write_json
    import agent.core.brain as brain_mod
    import datetime as dt
    from agent.core.approval import Gate
    atomic_write_json(brain_mod.WAKING_COUNT_FILE,
                      {"date": dt.date.today().isoformat(), "count": 99})

    class GotPastBudget(Exception):
        pass

    def sentinel(_options):
        raise GotPastBudget

    monkeypatch.setattr(brain_mod, "assert_waking_invariants", sentinel)
    # Reaching the sentinel (which is raised after the budget check) proves the
    # user-initiated waking was NOT refused for budget. Policy invariants are deliberately
    # loud — they propagate rather than being folded into a WakingResult.
    with pytest.raises(GotPastBudget):
        await brain.waking("hi", purpose="chat", gate=Gate(), system_prompt="x",
                           user_initiated=True)

    # And the same call WITHOUT the flag is still refused before reaching the sentinel.
    refused = await brain.waking("hi", purpose="explore", gate=Gate(), system_prompt="x")
    assert not refused.ok and "budget" in refused.error


# That the chat and its follow-up turns are marked user_initiated is run, not read, in
# tests/test_chat_handler.py (the owner is never refused for budget).


def test_budgets_are_generous_enough_for_a_living_agent():
    cfg = CompanionConfig()
    assert cfg.daily_waking_budget >= 200, "autonomous backstop too tight to live on"
    assert cfg.daily_token_energy >= 1_000_000, "energy budget too tight to live on"
