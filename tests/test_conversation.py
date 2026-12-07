"""Fred keeps the thread of a conversation between messages.

2026-11-21: the owner sent two links, Fred answered both, and four minutes later "Is there
anything to obtain or research from these?" got "I can't tell what 'these' is". Three causes,
each tested here with fakes (no CLI, no network, no real state):
  1. the same-day chat session was dropped after nearly every message, because a counter of
     BILLED tokens (the context counted once per step) was held against a cap meant for the
     conversation's SIZE: 44 drops in three weeks, 18 of 79 chat messages resumed;
  2. a fresh session got only a keyword search on the new message, and "these" matches nothing;
  3. Telegram cut a long paste in two and each half was answered alone.
"""
from __future__ import annotations

import asyncio
import json
import sys
import time
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import claude_agent_sdk
import pytest
from claude_agent_sdk import AssistantMessage, ResultMessage, TextBlock

from agent.common.config import CompanionConfig
from agent.core import brain as brain_mod
from agent.core.approval import Gate
from agent.interfaces import telegram_io as tg
from agent.memory import context
from agent.memory import db as db_mod
from agent.memory.episodic import Journal


@pytest.fixture()
def journal(tmp_path):
    conn = db_mod.connect(tmp_path / "t.sqlite")
    yield Journal(conn)
    conn.close()


def exchange(journal: Journal, owner: str, fred: str) -> None:
    journal.record_turn("owner", owner)
    journal.record("exchange", f"the owner: {owner[:400]} | Me: {fred[:400]}",
                   provenance="user-said", tags="chat")
    journal.record_turn("fred", fred)


# ------------------------------------------------------------------ 2. the window
def test_the_failure_of_november_21_a_follow_up_sees_the_last_exchange(journal):
    exchange(journal, "https://x.com/tufalabs/status/2123350647273631907",
             "The result is real, but the tweet is worded to sound bigger than it is. tufazip v2 "
             "is 105,388,353 bytes on the Large Text Compression Benchmark.")
    exchange(journal, "https://x.com/mykola/status/2079374972456255615",
             "The tweet is a prediction, not a report: Alpöge announced a proof of the Riemann "
             "hypothesis on Nov 20.")
    prompt = context.build_prompt_with_memory(
        journal, "Is therr anything to obtain or research from these for our system?")
    assert "<recent-conversation" in prompt and "tufazip v2" in prompt and "Riemann" in prompt
    assert prompt.index("tufazip") < prompt.index("Riemann"), "oldest first, like a transcript"
    assert prompt.endswith("from these for our system?")


def test_the_window_holds_what_fred_actually_said_not_400_characters_of_it(journal):
    answer = "Verdict first. " + "detail " * 300 + "THE_LAST_SENTENCE."
    exchange(journal, "what do you think of this paper", answer)
    prompt = context.build_prompt_with_memory(journal, "ok do it")
    assert "THE_LAST_SENTENCE." in prompt, "the journal's 400-character copy could not show this"


def test_a_long_paste_keeps_its_start_and_its_end(journal):
    paste = "Meister: first link " + "x" * 9000 + " Is there anything to obtain from these?"
    journal.record_turn("owner", paste)
    block, _ = context.conversation_window(journal)
    assert "Meister: first link" in block and "anything to obtain from these?" in block
    assert "characters cut" in block and len(block) < 4000


def test_the_window_is_bounded_and_drops_the_oldest_first(journal):
    for i in range(12):
        exchange(journal, f"question {i} " + "q" * 2000, f"answer {i} " + "a" * 4000)
    block, oldest = context.conversation_window(journal)
    assert len(block) < context.WINDOW_CHARS + 1500
    assert "answer 11" in block and "question 0 " not in block and oldest is not None


def test_old_talk_and_other_peoples_events_stay_out(journal):
    journal.record_turn("owner", "ancient message")
    with journal.conn:
        journal.conn.execute("UPDATE conversation SET ts = ?", (time.time() - 80 * 3600,))
    assert context.conversation_window(journal) == ("", None)
    journal.record("fact", "a fact about compression", provenance="web-observed")
    assert context.build_prompt_with_memory(journal, "hello") == "hello"


def test_an_exchange_is_not_shown_twice(journal):
    exchange(journal, "tell me about tufazip compression", "tufazip is a neural compressor.")
    prompt = context.build_prompt_with_memory(journal, "more about tufazip compression please")
    assert prompt.count("tufazip is a neural compressor") == 1
    assert "<episodic-memory" not in prompt, "the only keyword hit is already in the window"


def test_a_resumed_session_gets_neither_block(journal):
    exchange(journal, "hi", "hello")
    assert context.build_prompt_with_memory(journal, "next", resumed_thread=True) == "next"


def test_old_conversation_is_pruned(journal):
    journal.record_turn("owner", "old")
    with journal.conn:
        journal.conn.execute("UPDATE conversation SET ts = ?", (time.time() - 100 * 86400,))
    journal.record_turn("fred", "new")
    assert journal.prune_conversation() == 1
    assert [t.text for t in journal.recent_turns(hours=1e6)] == ["new"]


# That the chat path keeps both sides in full, his message after the prompt is built and
# before the waking, is run in tests/test_chat_handler.py.


# ------------------------------------------------------------------ 1. the thread cap
class FakeClient:
    """One waking of five steps: the context is 30,000 tokens, billed once per step."""
    opened: list = []
    last_usage: dict | None = {"input_tokens": 200, "cache_read_input_tokens": 29_000,
                               "cache_creation_input_tokens": 500, "output_tokens": 300}

    def __init__(self, options) -> None:
        FakeClient.opened.append(options)

    async def __aenter__(self) -> "FakeClient":
        return self

    async def __aexit__(self, *exc) -> bool:
        return False

    async def query(self, prompt: str) -> None:
        pass

    async def receive_response(self):
        yield AssistantMessage(content=[TextBlock(text="ok")], model="m",
                               usage=FakeClient.last_usage)
        yield ResultMessage(subtype="success", duration_ms=1, duration_api_ms=1, is_error=False,
                            num_turns=5, session_id="s1", total_cost_usd=0.4,
                            usage={"input_tokens": 1_000, "cache_read_input_tokens": 127_000,
                                   "cache_creation_input_tokens": 4_000, "output_tokens": 1_800})


@pytest.fixture()
def brain(tmp_path, monkeypatch):
    monkeypatch.delenv("CLAUDE_CODE_BYPASS_ALL_PERMISSIONS", raising=False)
    monkeypatch.setattr(brain_mod, "WAKING_COUNT_FILE", tmp_path / "count.json")
    monkeypatch.setattr(brain_mod, "THREAD_FILE", tmp_path / "thread.json")
    monkeypatch.setattr(brain_mod, "_own_login", lambda: {})
    monkeypatch.setattr(claude_agent_sdk, "ClaudeSDKClient", FakeClient)
    FakeClient.opened = []
    monkeypatch.setattr(FakeClient, "last_usage", FakeClient.last_usage)
    return brain_mod.Brain(CompanionConfig())


def chat(brain):
    return asyncio.run(brain.waking("hi", purpose="chat", gate=Gate(allowlist=frozenset()),
                                    system_prompt="sys", user_initiated=True,
                                    resume_thread=True))


def test_a_message_with_five_tool_steps_no_longer_ends_the_thread(brain):
    """Billed: 133,800 tokens. Conversation size: 30,000. The cap is 60,000."""
    assert chat(brain).ok
    saved = json.loads(brain_mod.THREAD_FILE.read_text(encoding="utf-8"))
    assert saved["tokens"] == 30_000, "the size of the conversation, not the bill"
    assert brain.has_thread()
    chat(brain)
    assert FakeClient.opened[1].resume == "s1", "the follow-up continues the same session"


def test_a_conversation_that_really_outgrew_the_cap_starts_fresh(brain, monkeypatch):
    monkeypatch.setattr(FakeClient, "last_usage", {"input_tokens": 70_000, "output_tokens": 500})
    chat(brain)
    assert not brain.has_thread()
    chat(brain)
    assert FakeClient.opened[1].resume is None


def test_without_per_step_usage_the_average_step_stands_in(brain, monkeypatch):
    monkeypatch.setattr(FakeClient, "last_usage", None)
    chat(brain)
    saved = json.loads(brain_mod.THREAD_FILE.read_text(encoding="utf-8"))
    assert saved["tokens"] == 133_800 // 5


# ------------------------------------------------------------------ 3. Telegram
def test_parts_of_one_long_message_are_joined_back():
    part1, part2 = "Meister: " + "x" * 3990, "…tail. Is there anything to obtain from these?"
    assert tg.merge_messages([part1, part2]) == part1 + "\n" + part2
    assert tg.merge_messages(["only one"]) == "only one"


def test_separate_messages_in_a_row_stay_separate_and_ordered():
    merged = tg.merge_messages(["https://x.com/a", "https://x.com/b", "anything from these?"])
    assert merged.startswith("[the owner sent these 3 messages in a row")
    assert merged.index("(1) https://x.com/a") < merged.index("(3) anything from these?")


class Bot:
    def __init__(self):
        self.sent = []

    async def send_chat_action(self, **kw):
        pass

    async def send_message(self, chat_id, text, reply_markup=None):
        self.sent.append(text)
        return SimpleNamespace(message_id=1000 + len(self.sent))


def make_interface(monkeypatch, on_message, pre_message=None):
    monkeypatch.setattr(tg, "COALESCE_SECONDS", 0.05)
    monkeypatch.setattr(tg.lifecycle, "get_state", lambda: tg.RunState.RUNNING)
    ti = tg.TelegramInterface(CompanionConfig(), asyncio.Event(), on_message,
                              pre_message=pre_message)
    ti.app = SimpleNamespace(bot=Bot())
    return ti


def update(text, forwarded=False, reply_to=None):
    reply = SimpleNamespace(message_id=reply_to) if reply_to is not None else None
    return SimpleNamespace(message=SimpleNamespace(text=text, reply_to_message=reply,
                                                   forward_origin=object() if forwarded else None),
                           effective_chat=SimpleNamespace(id=1))


def test_a_split_paste_and_a_burst_are_answered_once(monkeypatch):
    seen = []

    async def on_message(text):
        seen.append(text)
        await asyncio.sleep(0.2)                       # a waking in progress
        return f"reply {len(seen)}"

    async def scenario():
        ti = make_interface(monkeypatch, on_message)
        await ti._on_text(update("A" * 3990), None)    # Telegram's part one
        await ti._on_text(update("and the question"), None)   # part two, same second
        await asyncio.sleep(0.1)                       # the waking has started
        await ti._on_text(update("https://x.com/a"), None)    # sent while Fred is thinking
        await ti._on_text(update("what about this?"), None)
        await ti._drainer
        return ti

    ti = asyncio.run(scenario())
    assert len(seen) == 2, "two wakings, not four"
    assert seen[0] == "A" * 3990 + "\nand the question"
    assert "(1) https://x.com/a" in seen[1] and "(2) what about this?" in seen[1]
    assert ti.app.bot.sent == ["reply 1", "reply 2"]


def test_an_approval_is_answered_at_once_and_never_queued(monkeypatch):
    seen, gate = [], []

    async def on_message(text):
        seen.append(text)
        return "from the brain"

    async def pre_message(text, reply_card):
        if text.lower().startswith("approve"):
            gate.append(text)
            return None if text == "approve" else "look at openclaw too please"
        return text

    async def scenario():
        ti = make_interface(monkeypatch, on_message, pre_message)
        await ti._on_text(update("approve"), None)
        assert ti._drainer is None, "nothing was queued for the brain"
        await ti._on_text(update("approve, and look at openclaw too please"), None)
        await ti._drainer

    asyncio.run(scenario())
    assert gate == ["approve", "approve, and look at openclaw too please"]
    assert seen == ["look at openclaw too please"]


def test_only_a_reply_to_the_card_ties_his_words_to_it(monkeypatch):
    """The second audit's case: Fred asks "...just reply Confirmed", then posts a card
    quietly a minute later, so the owner's "Confirmed" is the first message after the card.
    Being newest proves nothing; only replying TO the card does."""
    seen_cards = []

    async def on_message(text):
        return "an answer"

    async def pre_message(text, reply_card):
        seen_cards.append(reply_card)
        return text

    async def scenario():
        ti = make_interface(monkeypatch, on_message, pre_message)
        ti.cfg.authorized_chat_id = 1
        await ti.send_to_owner("Shall I go on? Just reply Confirmed.")      # message 1001
        await ti.send_to_owner("🔐 Fred asks: code change", card_id="8db9c12f")   # 1002
        assert ti.card_messages == {1002: "8db9c12f"}
        await ti._on_text(update("Confirmed"), None)                  # typed on its own
        await ti._on_text(update("Confirmed", reply_to=1001), None)   # a reply to the question
        await ti._on_text(update("approve", reply_to=1002), None)     # a reply to the card
        await ti._drainer

    asyncio.run(scenario())
    assert seen_cards == [None, None, "8db9c12f"]


def test_a_forwarded_message_never_reaches_the_gate(monkeypatch):
    seen, gate = [], []

    async def on_message(text):
        seen.append(text)
        return "noted"

    async def pre_message(text, reply_card):
        gate.append(text)
        return None

    async def scenario():
        ti = make_interface(monkeypatch, on_message, pre_message)
        await ti._on_text(update("Confirmed. Binance lists XYZ tomorrow", forwarded=True), None)
        await ti._drainer

    asyncio.run(scenario())
    assert gate == [] and seen == ["Confirmed. Binance lists XYZ tomorrow"]


def test_a_gate_fault_never_passes_the_message_on_unread(monkeypatch):
    seen = []

    async def on_message(text):
        seen.append(text)
        return "from the brain"

    async def pre_message(text, reply_card):
        raise RuntimeError("database is locked")

    async def scenario():
        ti = make_interface(monkeypatch, on_message, pre_message)
        await ti._on_text(update("approve"), None)
        assert ti._drainer is None
        return ti

    ti = asyncio.run(scenario())
    assert seen == [] and "send it again" in ti.app.bot.sent[0]


def test_busy_means_a_message_is_waiting_or_being_answered(monkeypatch):
    async def on_message(text):
        await asyncio.sleep(0.1)
        return "done"

    async def scenario():
        ti = make_interface(monkeypatch, on_message)
        assert not ti.busy
        await ti._on_text(update("hello"), None)
        assert ti.busy
        await ti._drainer
        assert not ti.busy

    asyncio.run(scenario())
