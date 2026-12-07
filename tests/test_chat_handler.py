"""The chat handler, run with a fake brain (agent/core/chat.py).

Until 2026-12-02 the chat path was five nested functions inside runtime.mount_components
and no test could call them, so sixteen tests read their source text instead. Text that
still matched kept those green through three faults in the wiring (a server attached
without the gate knowing, follow-up turns charged to Fred, a follow-up turn that lost
what the first had read). These tests call the handler and look at what it asks the brain
for. Nothing here reads the PC's real MCP registry, real identity files or real state.
"""
from __future__ import annotations

import asyncio
import sys
import time
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import pytest

from agent.common.config import CompanionConfig
from agent.core import capabilities, chat as chat_mod, check_first, pending
from agent.core.approval import TextOutcome
from agent.core.brain import WakingResult
from agent.core.chat import CHAT_ALLOWLIST, ChatHandler
from agent.core.companion_tools import (CHAT_TOOL_NAMES, GITHUB_TOOL_NAMES,
                                        HISTORY_TOOL_NAMES, PC_TOOL_NAMES, WRITE_TOOL_NAMES)
from agent.interfaces.telegram_io import FILE_NOTE
from agent.memory import context
from agent.memory import db as db_mod
from agent.memory.episodic import Journal

SPECS = {name: {"command": "x", "args": [name]} for name in (
    *capabilities.CORE_SERVERS, "book-reader-mcp", "github", "sqlite-mcp")}


class FakeBrain:
    """Records every waking it is asked for and answers from a script."""

    def __init__(self, *replies: WakingResult, thread: bool = False) -> None:
        self.replies = list(replies)
        self.calls: list[SimpleNamespace] = []
        self.thread = thread
        self.before_reply = None          # called with the call, before the answer

    def has_thread(self) -> bool:
        return self.thread

    async def waking(self, prompt: str, **kw) -> WakingResult:
        call = SimpleNamespace(prompt=prompt, **kw)
        self.calls.append(call)
        if self.before_reply is not None:
            self.before_reply(call)
        return self.replies.pop(0) if self.replies else WakingResult(ok=True, text="ok",
                                                                    session_id="s")


class FakeBroker:
    def __init__(self, outcome: TextOutcome | None = None, fail: bool = False) -> None:
        self.outcome, self.fail, self.seen = outcome, fail, []

    async def maybe_handle_text(self, text, reply_card=None):
        self.seen.append((text, reply_card))
        if self.fail:
            raise RuntimeError("gate broke")
        return self.outcome

    def reminder(self):
        return None


@pytest.fixture()
def journal(tmp_path):
    conn = db_mod.connect(tmp_path / "t.sqlite")
    yield Journal(conn)
    conn.close()


@pytest.fixture(autouse=True)
def hermetic(monkeypatch):
    monkeypatch.setattr(capabilities, "load_server_specs", lambda: dict(SPECS))
    monkeypatch.setattr(context, "build_system_prompt",
                        lambda cfg, *, purpose, journal, **kw: f"WORK for {purpose}")


def handler(journal, brain, *, broker=None, requests=None):
    sent, cards, ledger = [], [], []

    async def send_card(*a, **kw):
        cards.append(a)

    async def send_to_owner(text):
        sent.append(text)

    h = ChatHandler(brain=brain, journal=journal, cfg=CompanionConfig(),
                    broker=broker or FakeBroker(),
                    capability_requests=requests or pending.CapabilityRequests(journal.conn),
                    ledger=lambda purpose, result: ledger.append((purpose, result)),
                    send_card=send_card, send_to_owner=send_to_owner,
                    companion_server={"type": "sdk"})
    return h, SimpleNamespace(sent=sent, cards=cards, ledger=ledger)


def run(coro):
    return asyncio.run(coro)


# ------------------------------------------------------------------ what a chat may reach
def test_the_chat_allowlist_holds_every_group_a_free_waking_has():
    for group in (CHAT_TOOL_NAMES, PC_TOOL_NAMES, WRITE_TOOL_NAMES, HISTORY_TOOL_NAMES,
                  GITHUB_TOOL_NAMES):
        assert group <= CHAT_ALLOWLIST
    assert "mcp__companion__github_read" in CHAT_ALLOWLIST


def test_what_is_attached_is_what_the_gate_knows(journal):
    """Capability parity: every routed server is attached AND named to the gate. A server
    attached without the gate knowing has all its tools refused (C-07)."""
    for text in ("hello", "what books do I have?", "look at the pull request on github"):
        brain = FakeBrain()
        h, _ = handler(journal, brain)
        run(h.chat(text))
        call = brain.calls[0]
        attached = set(call.mcp_servers) - {"companion"}
        assert attached == set(call.gate.read_only_servers), text
        assert set(capabilities.CORE_SERVERS) & set(SPECS) <= attached
        assert call.gate.allowlist == CHAT_ALLOWLIST
    assert "github" in attached                  # the last message meant GitHub


def test_owner_is_never_refused_for_budget_and_the_follow_up_turns_are_his_too(journal, monkeypatch):
    monkeypatch.setattr(check_first, "reason", lambda text, used: ("offer", "shall I check"))
    monkeypatch.setattr(check_first, "kept", lambda text: None)
    requests = pending.CapabilityRequests(journal.conn)
    brain = FakeBrain(WakingResult(ok=True, text="first", session_id="s1"),
                      WakingResult(ok=True, text="second", session_id="s1"),
                      WakingResult(ok=True, text="third", session_id="s1"))
    brain.before_reply = lambda call: (requests.add("sqlite-mcp", "need it")
                                       if call.purpose == "chat" else None)
    h, seen = handler(journal, brain, requests=requests)
    assert run(h.chat("hello")) == "third"
    assert [c.purpose for c in brain.calls] == ["chat", "chat-tools", "chat-check"]
    assert all(c.user_initiated is True for c in brain.calls)
    assert [p for p, _ in seen.ledger] == ["chat", "chat-tools", "chat-check"]


def test_a_server_fred_asks_for_is_attached_in_the_same_conversation(journal):
    requests = pending.CapabilityRequests(journal.conn)
    first = WakingResult(ok=True, text="I need the database", session_id="s1",
                         outside=["a link"], tools_used=["mcp__companion__recall"])
    brain = FakeBrain(first, WakingResult(ok=True, text="here it is", session_id="s1"))
    brain.before_reply = lambda call: (requests.add("sqlite-mcp", "to look")
                                       if call.purpose == "chat" else None)
    h, _ = handler(journal, brain, requests=requests)
    assert run(h.chat("hello")) == "here it is"
    again = brain.calls[1]
    assert "sqlite-mcp" in again.mcp_servers and "sqlite-mcp" in again.gate.read_only_servers
    assert again.resume_session == "s1" and again.resume_thread is True
    assert again.prior is first, "the further turn carries what the first one read (C-02)"
    assert again.system_prompt == brain.calls[0].system_prompt
    assert requests.pop_all() == []


def test_a_server_asked_for_before_the_message_rides_on_the_first_turn(journal):
    requests = pending.CapabilityRequests(journal.conn)
    requests.add("sqlite-mcp", "earlier")
    brain = FakeBrain()
    h, _ = handler(journal, brain, requests=requests)
    run(h.chat("hello"))
    assert len(brain.calls) == 1 and "sqlite-mcp" in brain.calls[0].mcp_servers
    assert "sqlite-mcp" in brain.calls[0].gate.read_only_servers


def test_a_request_made_in_a_failed_waking_is_kept_for_the_next_one(journal):
    requests = pending.CapabilityRequests(journal.conn)
    brain = FakeBrain(WakingResult(ok=True, text="", session_id=None))
    brain.before_reply = lambda call: requests.add("sqlite-mcp", "to look")
    h, _ = handler(journal, brain, requests=requests)
    run(h.chat("hello"))
    assert len(brain.calls) == 1
    assert requests.pop_all() == ["sqlite-mcp"]


# ------------------------------------------------------------------ check first
def test_the_check_turn_runs_on_the_same_session_with_the_same_system_prompt(journal, monkeypatch):
    monkeypatch.setattr(check_first, "reason", lambda text, used: ("offer", "shall I check"))
    monkeypatch.setattr(check_first, "kept", lambda text: None)
    first = WakingResult(ok=True, text="I have not checked. Shall I?", session_id="s9")
    brain = FakeBrain(first, WakingResult(ok=True, text="Checked: it is so.", session_id="s9"))
    h, _ = handler(journal, brain)
    assert run(h.chat("is it so?")) == "Checked: it is so."
    check = brain.calls[1]
    assert check.purpose == "chat-check" and check.max_turns == check_first.TURNS
    assert check.resume_session == "s9" and check.prior is first
    assert check.system_prompt == brain.calls[0].system_prompt, "the cached prefix is reused"
    assert check.gate.read_only_servers == brain.calls[0].gate.read_only_servers
    assert journal.recent_turns()[-1].text == "Checked: it is so."


def test_a_kept_reply_with_no_lookup_is_written_down_as_a_failure(journal, monkeypatch):
    monkeypatch.setattr(check_first, "reason", lambda text, used: ("offer", "shall I check"))
    monkeypatch.setattr(check_first, "kept", lambda text: "it was fine")
    monkeypatch.setattr(check_first, "searched", lambda used: False)
    brain = FakeBrain(WakingResult(ok=True, text="Shall I check?", session_id="s"),
                      WakingResult(ok=True, text="KEEP", session_id="s"))
    h, _ = handler(journal, brain)
    assert run(h.chat("is it so?")) == "Shall I check?"
    row = journal.conn.execute("SELECT content FROM events WHERE tags='check-first,failure'"
                               ).fetchone()
    assert row is not None and "kept it without any lookup" in row["content"]


# ------------------------------------------------------------------ what is written down
def test_both_sides_are_kept_in_full_and_his_message_before_the_waking(journal):
    long_reply = "word " * 400
    brain = FakeBrain(WakingResult(ok=True, text=long_reply, session_id="s"))
    seen_at_waking: list[list[str]] = []
    brain.before_reply = lambda call: seen_at_waking.append(
        [t.text for t in journal.recent_turns()])
    h, _ = handler(journal, brain)
    run(h.chat("a question of mine"))
    assert seen_at_waking == [["a question of mine"]], "kept even if the waking then fails"
    assert brain.calls[0].prompt.count("a question of mine") == 1, "not twice in the prompt"
    turns = journal.recent_turns()
    assert [t.role for t in turns] == ["owner", "fred"] and turns[1].text == long_reply


def test_a_failed_waking_says_so_and_keeps_his_message(journal):
    brain = FakeBrain(WakingResult(ok=False, error="timeout"))
    h, _ = handler(journal, brain)
    assert run(h.chat("hello")) == "(waking failed: timeout)"
    assert [t.role for t in journal.recent_turns()] == ["owner"]


def test_an_empty_reply_is_explained_never_bare(journal):
    brain = FakeBrain(WakingResult(ok=True, text="", session_id=None, ran_out=True))
    h, _ = handler(journal, brain)
    reply = run(h.chat("hello"))
    assert "ran out before writing an answer" in reply and "(empty reply)" not in reply
    brain = FakeBrain(WakingResult(ok=True, text="", session_id=None))
    h, _ = handler(journal, brain)
    assert "finished without writing anything" in run(h.chat("hello"))


# ------------------------------------------------------------------ outside text in the prompt
@pytest.mark.parametrize("text, mark", [
    ("look at https://example.com/x", "a link in the conversation"),
    ("x" * 1600, "a long message"),
    (f"{FILE_NOTE} report.pdf", "a file the owner sent"),
])
def test_outside_text_already_in_the_prompt_is_named_to_the_brain(journal, text, mark):
    brain = FakeBrain()
    h, _ = handler(journal, brain)
    run(h.chat(text))
    assert mark in brain.calls[0].outside


def test_observed_memory_and_a_private_memory_are_marks_too(journal):
    from agent.core import taint
    h, _ = handler(journal, FakeBrain())
    assert h.marks_in("hi", "[x|web-observed] something") == ["observed content in my memory"]
    assert h.marks_in("hi", f"[x|{taint.PRIVATE_PROVENANCE}] something") == [taint.PRIVATE]
    assert h.marks_in("hi", "nothing special") == []


# ------------------------------------------------------------------ approvals first
def test_an_approval_never_reaches_the_brain(journal):
    brain = FakeBrain()
    broker = FakeBroker(TextOutcome(reply="Approved.", acted=True))
    h, seen = handler(journal, brain, broker=broker)
    assert run(h.pre_message("approve", "card-1")) is None
    assert broker.seen == [("approve", "card-1")] and brain.calls == []
    assert seen.cards and seen.cards[0][0] == "Approved."


def test_what_he_wrote_besides_the_decision_goes_on_with_a_note(journal):
    broker = FakeBroker(TextOutcome(reply="Approved.", rest="and how are you?",
                                    approved=["the skill"], acted=True))
    h, _ = handler(journal, FakeBrain(), broker=broker)
    rest = run(h.pre_message("approve, and how are you?", "card-1"))
    assert rest.endswith("and how are you?") and "carried out the owner's approval" in rest
    broker.outcome = TextOutcome(reply="Tap the button.", rest="what does it do?")
    rest = run(h.pre_message("what does it do?", None))
    assert "NOTHING is decided yet" in rest


def test_a_broken_gate_fails_closed_on_a_decision_and_lets_talk_through(journal):
    h, seen = handler(journal, FakeBrain(), broker=FakeBroker(fail=True))
    assert run(h.pre_message("approve", "card-1")) is None
    assert "did nothing with" in seen.sent[0]
    assert run(h.pre_message("how was your day?", None)) == "how was your day?"


def test_the_local_pipe_has_no_card_so_words_never_decide(journal):
    broker = FakeBroker(TextOutcome(reply="Waiting on Telegram."))
    brain = FakeBrain()
    h, _ = handler(journal, brain, broker=broker)
    assert run(h.on_message("approve")) == "Waiting on Telegram."
    assert broker.seen == [("approve", None)] and brain.calls == []


# ------------------------------------------------------------------ after a restart
def test_a_message_that_never_got_its_answer_is_answered_once(journal):
    journal.record_turn("fred", "earlier answer")
    journal.record_turn("owner", "are you there?")
    h, seen = handler(journal, FakeBrain(WakingResult(ok=True, text="Yes.", session_id="s")))
    owed = h.unanswered()
    assert owed is not None and owed[0] == "are you there?"
    assert journal.conn.execute("SELECT value FROM kv WHERE key=?",
                                (chat_mod.UNANSWERED_KEY,)).fetchone() is not None, \
        "marked as tried before the attempt, so a crash cannot repeat it"
    assert h.unanswered() is None, "tried once, not at every boot"
    run(h.answer_unanswered(*owed))
    assert "restarted before I answered" in seen.sent[0] and seen.sent[0].endswith("Yes.")
    assert [t.role for t in journal.recent_turns()] == ["fred", "owner", "fred"], \
        "his message is not written a second time"


def test_nothing_is_owed_when_fred_spoke_last_or_the_message_is_old(journal):
    h, _ = handler(journal, FakeBrain())
    assert h.unanswered() is None
    journal.record_turn("owner", "hello")
    journal.record_turn("fred", "hi")
    assert h.unanswered() is None
    journal.record_turn("owner", "old one")
    with journal.conn:
        journal.conn.execute("UPDATE conversation SET ts=? WHERE text='old one'",
                             (time.time() - (chat_mod.UNANSWERED_HOURS + 1) * 3600,))
        journal.conn.execute("UPDATE conversation SET ts=? WHERE text!='old one'",
                             (time.time() - (chat_mod.UNANSWERED_HOURS + 2) * 3600,))
    assert h.unanswered() is None


def test_messages_left_in_telegrams_inbox_become_the_message_to_answer(journal):
    pending.kv_set(journal.conn, chat_mod.INBOX_KEY,
                   {"ts": time.time(), "items": ["first part", "second part"]})
    h, _ = handler(journal, FakeBrain())
    owed = h.unanswered()
    assert owed is not None and "first part" in owed[0] and "second part" in owed[0]
    assert pending.kv_get(journal.conn, chat_mod.INBOX_KEY) is None


def test_the_runtime_hands_telegram_and_the_pipe_the_handler():
    """The one thing left to read as text: that the start-up function wires the handler
    in (it cannot be run in a test; everything it wires is run above)."""
    src = (ROOT / "agent" / "runtime.py").read_text(encoding="utf-8")
    assert "chat_handler.chat, on_callback=on_callback" in src
    assert "pre_message=chat_handler.pre_message" in src
    assert "LocalServer(chat_handler.on_message)" in src
    assert "chat_handler.companion_server = companion_server" in src
    assert src.index("owed = chat_handler.unanswered()") < src.index('name="answer-unanswered"')
    assert "async def chat(" not in src and "async def read_approval(" not in src


# ------------------------------------------- audit round 2: the label on what Fred writes
def test_what_fred_writes_while_he_holds_a_private_file_keeps_the_label(journal):
    from agent.core import taint
    brain = FakeBrain(WakingResult(ok=True, text="The rent is 1200.", session_id="s",
                                   outside=[taint.PRIVATE]))
    h, _ = handler(journal, brain)
    run(h.chat("what does the file say?"))
    turns = journal.recent_turns()
    assert [t.private for t in turns] == [False, True]
    row = journal.conn.execute("SELECT content FROM events WHERE kind='exchange'").fetchone()
    assert row["content"].startswith(taint.PRIVATE_PREFIX)
    # the next message, on a session that starts fresh: the window shows his reply with
    # the label, and the chat names it to the brain
    prompt = context.build_prompt_with_memory(journal, "and then?")
    assert "The rent is 1200." in prompt and taint.PRIVATE in h.marks_in("and then?", prompt)


def test_a_clean_chat_writes_no_label(journal):
    from agent.core import taint
    h, _ = handler(journal, FakeBrain(WakingResult(ok=True, text="Hello.", session_id="s",
                                                   outside=["a link"])))
    run(h.chat("hello"))
    assert not any(t.private for t in journal.recent_turns())
    assert taint.PRIVATE_LABEL not in context.build_prompt_with_memory(journal, "and then?")
