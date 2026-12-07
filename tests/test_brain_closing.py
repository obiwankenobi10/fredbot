"""A waking that runs out of steps still answers.

2026-11-08/09: four chats in a row reached the owner as "(empty reply)". Fred spent all 15 steps
reading his own code, the SDK stopped him at max_turns, and nothing had been written. Now
such a waking gets one closing turn on the same session with every tool denied. A fake SDK
client only: no CLI, no network, no real state files.
"""
from __future__ import annotations

import asyncio
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import claude_agent_sdk
import pytest
from claude_agent_sdk import AssistantMessage, ResultMessage, TextBlock

from agent.common.config import CompanionConfig
from agent.core import brain as brain_mod
from agent.core.approval import Gate


def result(turns: int, *, reason: str = "completed", subtype: str = "success",
           sid: str = "s1", cost: float = 0.1) -> ResultMessage:
    return ResultMessage(subtype=subtype, duration_ms=1, duration_api_ms=1, is_error=False,
                         num_turns=turns, session_id=sid, total_cost_usd=cost,
                         usage={"input_tokens": 100, "output_tokens": 10},
                         terminal_reason=reason)


def said(text: str) -> AssistantMessage:
    return AssistantMessage(content=[TextBlock(text=text)], model="m")


class FakeClient:
    """Plays one scripted list of messages per session opened."""
    script: list[list] = []
    opened: list = []
    prompts: list[str] = []

    def __init__(self, options) -> None:
        FakeClient.opened.append(options)

    async def __aenter__(self) -> "FakeClient":
        return self

    async def __aexit__(self, *exc) -> bool:
        return False

    async def query(self, prompt: str) -> None:
        FakeClient.prompts.append(prompt)

    async def receive_response(self):
        for message in FakeClient.script.pop(0):
            yield message


@pytest.fixture()
def brain(tmp_path, monkeypatch):
    monkeypatch.delenv("CLAUDE_CODE_BYPASS_ALL_PERMISSIONS", raising=False)
    monkeypatch.setattr(brain_mod, "WAKING_COUNT_FILE", tmp_path / "count.json")
    monkeypatch.setattr(brain_mod, "THREAD_FILE", tmp_path / "thread.json")
    monkeypatch.setattr(brain_mod, "_own_login", lambda: {})
    monkeypatch.setattr(claude_agent_sdk, "ClaudeSDKClient", FakeClient)
    FakeClient.script, FakeClient.opened, FakeClient.prompts = [], [], []
    return brain_mod.Brain(CompanionConfig())


def wake(brain, **kw):
    return asyncio.run(brain.waking("Fix this", purpose="chat", gate=Gate(allowlist=frozenset({"t"})),
                                    system_prompt="sys", user_initiated=True, **kw))


def test_out_of_steps_with_nothing_written_gets_one_tool_free_closing_turn(brain):
    FakeClient.script = [[result(16, reason="max_turns", sid="s1", cost=0.4)],
                         [said("I read brain.py; the fix is X. Next: stage it."),
                          result(1, sid="s1", cost=0.05)]]
    out = wake(brain)
    assert out.ok and out.text.startswith("I read brain.py") and not out.ran_out
    main, closing = FakeClient.opened
    assert closing.resume == "s1" and closing.max_turns == brain_mod.CLOSING_TURNS
    assert FakeClient.prompts[1] == brain_mod.CLOSING_PROMPT
    assert closing.system_prompt == main.system_prompt and closing.mcp_servers == main.mcp_servers
    denied = asyncio.run(closing.can_use_tool("t", {}, None))
    assert getattr(denied, "behavior", "") == "deny", "every tool closed in the closing turn"
    assert out.cost_usd == pytest.approx(0.45) and out.usage["num_turns"] == 17


def test_the_older_subtype_also_counts_as_running_out(brain):
    FakeClient.script = [[result(15, reason=None, subtype="error_max_turns")],
                         [said("Short answer."), result(1)]]
    assert wake(brain).text == "Short answer."


def test_a_normal_answer_never_triggers_a_closing_turn(brain):
    FakeClient.script = [[said("Done."), result(3)]]
    out = wake(brain)
    assert out.text == "Done." and len(FakeClient.opened) == 1


def test_text_written_before_the_limit_is_enough(brain):
    FakeClient.script = [[said("Partial answer."), result(15, reason="max_turns")]]
    assert wake(brain).text == "Partial answer." and len(FakeClient.opened) == 1


def test_if_the_closing_turn_also_writes_nothing_the_caller_knows(brain):
    FakeClient.script = [[result(15, reason="max_turns")], [result(2, reason="max_turns")]]
    out = wake(brain)
    assert out.ok and out.text == "" and out.ran_out
    # what the owner is then told: tests/test_chat_handler.py (an empty reply is explained)


def test_a_failing_closing_turn_does_not_lose_the_waking(brain):
    FakeClient.script = [[result(15, reason="max_turns")]]   # second session: script empty
    out = wake(brain)
    assert out.ok and out.ran_out and out.cost_usd == pytest.approx(0.1)


def test_chat_carries_the_answer_first_rule():
    from agent.memory import context
    cfg = CompanionConfig()
    rule = context.chat_rule(cfg)
    assert f"{cfg.waking_max_turns} steps" in rule and "Answer him first" in rule
