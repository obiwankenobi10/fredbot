"""The owner's chats run on Opus 5.5, Fred's own wakings on Sonnet 5.5 (design decision, 2026-11-17).

Before that one model (Sonnet 5) served every waking. A fake SDK client only: no CLI, no
network, no real state files.
"""
from __future__ import annotations

import asyncio
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import claude_agent_sdk
import pytest
from claude_agent_sdk import AssistantMessage, ResultMessage, TextBlock

from agent.common import config as config_mod
from agent.common.config import CompanionConfig
from agent.core import brain as brain_mod
from agent.core.approval import Gate


class FakeClient:
    opened: list = []
    reply: str = "ok"
    cost: float = 0.01

    def __init__(self, options) -> None:
        FakeClient.opened.append(options)

    async def __aenter__(self) -> "FakeClient":
        return self

    async def __aexit__(self, *exc) -> bool:
        return False

    async def query(self, prompt: str) -> None:
        pass

    async def receive_response(self):
        yield AssistantMessage(content=[TextBlock(text=FakeClient.reply)], model="m")
        yield ResultMessage(subtype="success", duration_ms=1, duration_api_ms=1, is_error=False,
                            num_turns=1, session_id="s-new", total_cost_usd=FakeClient.cost,
                            usage={"input_tokens": 100, "output_tokens": 10})


@pytest.fixture()
def brain(tmp_path, monkeypatch):
    monkeypatch.delenv("CLAUDE_CODE_BYPASS_ALL_PERMISSIONS", raising=False)
    monkeypatch.setattr(brain_mod, "WAKING_COUNT_FILE", tmp_path / "count.json")
    monkeypatch.setattr(brain_mod, "THREAD_FILE", tmp_path / "thread.json")
    monkeypatch.setattr(brain_mod, "_own_login", lambda: {})
    monkeypatch.setattr(claude_agent_sdk, "ClaudeSDKClient", FakeClient)
    FakeClient.opened, FakeClient.reply, FakeClient.cost = [], "ok", 0.01
    return brain_mod.Brain(CompanionConfig())


def wake(brain, *, chat: bool, **kw):
    return asyncio.run(brain.waking("hi", purpose="chat" if chat else "explore",
                                    gate=Gate(allowlist=frozenset()), system_prompt="sys",
                                    user_initiated=chat, **kw))


def test_the_defaults_are_owners_choice():
    cfg = CompanionConfig()
    assert cfg.model_for(chat=True) == ("claude-opus-5-5", "high")
    assert cfg.model_for(chat=False) == ("claude-sonnet-5-5", "high")


def test_chats_run_on_the_chat_model_and_own_wakings_on_the_waking_model(brain):
    assert wake(brain, chat=True).ok and wake(brain, chat=False).ok
    chat, own = FakeClient.opened
    assert (chat.model, chat.effort) == ("claude-opus-5-5", "high")
    assert (own.model, own.effort) == ("claude-sonnet-5-5", "high")


def test_the_prompt_names_the_model_that_actually_runs(brain):
    wake(brain, chat=True)
    wake(brain, chat=False)
    chat, own = FakeClient.opened
    assert chat.system_prompt.endswith("This waking runs on claude-opus-5-5, effort high.")
    assert own.system_prompt.endswith("This waking runs on claude-sonnet-5-5, effort high.")


def test_a_thread_from_another_model_is_not_resumed(brain):
    brain_mod.THREAD_FILE.write_text(json.dumps(
        {"date": brain_mod._today(), "session_id": "s-sonnet5", "tokens": 500,
         "model": "claude-sonnet-5"}), encoding="utf-8")
    assert not brain.has_thread()
    wake(brain, chat=True, resume_thread=True)
    assert FakeClient.opened[0].resume is None
    saved = json.loads(brain_mod.THREAD_FILE.read_text(encoding="utf-8"))
    assert saved["session_id"] == "s-new" and saved["model"] == "claude-opus-5-5"


def test_a_thread_written_before_models_were_recorded_starts_fresh(brain):
    brain_mod.THREAD_FILE.write_text(json.dumps(
        {"date": brain_mod._today(), "session_id": "s-old", "tokens": 500}), encoding="utf-8")
    assert not brain.has_thread()
    wake(brain, chat=True, resume_thread=True)
    assert FakeClient.opened[0].resume is None


def test_a_thread_on_the_same_model_is_resumed(brain):
    wake(brain, chat=True, resume_thread=True)
    assert brain.has_thread()
    wake(brain, chat=True, resume_thread=True)
    assert FakeClient.opened[1].resume == "s-new"


def test_a_refused_request_is_a_failed_waking_not_a_reply(brain):
    # Seen live 2026-11-17 from Fred's CLI 2.1.252 asked for claude-opus-5-5.
    FakeClient.reply, FakeClient.cost = ("API Error: 400 Claude Code 2.1.252 does not support "
                                         "this model; version 2.1.280 or newer is required."), 0
    out = wake(brain, chat=True)
    assert not out.ok and out.text == "" and "2.1.280 or newer" in out.error


def test_a_paid_reply_that_quotes_an_api_error_is_still_a_reply(brain):
    FakeClient.reply = "API Error: 400 is what the exchange returned; here is why."
    assert wake(brain, chat=True).ok


def test_a_config_file_without_the_chat_keys_still_loads(tmp_path, monkeypatch):
    path = tmp_path / "config.json"
    path.write_text(json.dumps({"model_id": "claude-sonnet-5-5", "reasoning_effort": "high"}),
                    encoding="utf-8")
    monkeypatch.setattr(config_mod.paths, "CONFIG_FILE", path)
    cfg = config_mod.load()
    assert cfg.model_for(chat=True) == ("claude-opus-5-5", "high")
    assert "chat_model_id" not in cfg.extra
