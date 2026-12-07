"""One waking's state stays that waking's (Gemini review C-02, C-06, T-05; 2026-12-02).

Until then the record of what a waking had read and used lived in module state that a
waking still WAITING for the lock reset, and callers read that module state after the
waking had ended. Two wakings are overlapped here on purpose. A fake SDK client only: no
CLI, no network, no real state files. These tests run the brain; none reads its source.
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

from agent.common.config import CompanionConfig
from agent.core import brain as brain_mod
from agent.core import context_budget, taint
from agent.core.approval import Gate

WEB = "mcp__searxng__web_url_read"
BOOK = "mcp__book-reader-mcp__book_read_pages"


def result(*, sid: str = "s1", cost: float | None = 0.1, is_error: bool = False,
           turns: int = 2) -> ResultMessage:
    return ResultMessage(subtype="success", duration_ms=1, duration_api_ms=1, is_error=is_error,
                         num_turns=turns, session_id=sid, total_cost_usd=cost,
                         usage={"input_tokens": 100, "output_tokens": 10},
                         terminal_reason="completed")


def said(text: str) -> AssistantMessage:
    return AssistantMessage(content=[TextBlock(text=text)], model="m")


class Session:
    """What one waking does while it runs: tools it calls, a pause, its reply."""

    def __init__(self, reply: str = "Done.", tools: tuple[str, ...] = (),
                 chars: dict[str, int] | None = None, pause: asyncio.Event | None = None,
                 started: asyncio.Event | None = None, final: ResultMessage | None = None):
        self.reply, self.tools, self.chars = reply, tools, chars or {}
        self.pause, self.started, self.final = pause, started, final or result()


class FakeClient:
    """Plays the Session queued for each waking, in the order wakings get the lock."""
    queue: list[Session] = []
    opened: list = []

    def __init__(self, options) -> None:
        FakeClient.opened.append(options)
        self.options = options
        self.session = FakeClient.queue.pop(0)

    async def __aenter__(self) -> "FakeClient":
        return self

    async def __aexit__(self, *exc) -> bool:
        return False

    async def query(self, prompt: str) -> None:
        pass

    async def receive_response(self):
        s = self.session
        for tool in s.tools:                       # the gate notes each allowed call
            await self.options.can_use_tool(tool, {}, None)
        for tool, n in s.chars.items():            # the result capper counts what came back
            context_budget.WAKING[tool] = context_budget.WAKING.get(tool, 0) + n
        if s.started is not None:
            s.started.set()
        if s.pause is not None:
            await s.pause.wait()
        yield said(s.reply)
        yield s.final


@pytest.fixture()
def brain(tmp_path, monkeypatch):
    monkeypatch.delenv("CLAUDE_CODE_BYPASS_ALL_PERMISSIONS", raising=False)
    monkeypatch.setattr(brain_mod, "WAKING_COUNT_FILE", tmp_path / "count.json")
    monkeypatch.setattr(brain_mod, "THREAD_FILE", tmp_path / "thread.json")
    monkeypatch.setattr(brain_mod, "_own_login", lambda: {})
    monkeypatch.setattr(claude_agent_sdk, "ClaudeSDKClient", FakeClient)
    FakeClient.queue, FakeClient.opened = [], []
    taint.reset()
    context_budget.reset_waking()
    cfg = CompanionConfig()
    cfg.daily_waking_budget = 3
    return brain_mod.Brain(cfg)


def gate(*tools: str) -> Gate:
    return Gate(allowlist=frozenset(tools))


async def wake(brain, purpose: str = "explore", tools: tuple[str, ...] = (), **kw):
    return await brain.waking("task", purpose=purpose, gate=gate(*tools), system_prompt="sys",
                              **kw)


# ------------------------------------------------------------- C-02: overlapping wakings
def test_a_waiting_waking_does_not_wipe_the_record_of_the_running_one(brain):
    async def scenario():
        release, started = asyncio.Event(), asyncio.Event()
        FakeClient.queue = [
            Session("I read 14 pages.", tools=(BOOK,), chars={BOOK: 9000}, pause=release,
                    started=started),
            Session("Hello the owner.", tools=("mcp__companion__recall",)),
        ]
        reading = asyncio.create_task(wake(brain, "reading", (BOOK,), counted=False))
        await started.wait()                       # the reading session holds the lock
        chat = asyncio.create_task(wake(brain, "chat", ("mcp__companion__recall",),
                                        user_initiated=True))
        for _ in range(5):                         # the chat reaches the lock and waits
            await asyncio.sleep(0)
        assert taint.used() == ["book_read_pages"], "the waiting chat reset the running waking"
        assert context_budget.WAKING == {BOOK: 9000}
        release.set()
        return await reading, await chat

    reading, chat = asyncio.run(scenario())
    assert reading.tool_chars == {BOOK: 9000} and reading.tools_used == ["book_read_pages"]
    assert reading.outside == ["book_read_pages"]
    assert chat.tools_used == ["recall"] and chat.outside == [] and chat.tool_chars == {}


def test_a_result_keeps_its_record_after_the_next_waking_has_run(brain):
    async def scenario():
        FakeClient.queue = [Session("Read a page.", tools=(WEB,), chars={WEB: 700}),
                            Session("Nothing read.")]
        first = await wake(brain, "chat", (WEB,), user_initiated=True)
        await wake(brain, "explore")
        return first

    first = asyncio.run(scenario())
    assert first.outside == ["web_url_read"] and first.tools_used == ["web_url_read"]
    assert taint.outside() == [] and taint.used() == []        # the module moved on


def test_a_follow_up_turn_carries_what_the_first_one_read_whatever_ran_between(brain):
    async def scenario():
        FakeClient.queue = [Session("First answer.", tools=(WEB,)),
                            Session("An unrelated waking."),
                            Session("Checked and rewritten.", tools=("mcp__companion__recall",))]
        first = await wake(brain, "chat", (WEB,), user_initiated=True)
        await wake(brain, "explore")                         # resets the module state
        again = await wake(brain, "chat-check", ("mcp__companion__recall",),
                           user_initiated=True, resume_session=first.session_id, prior=first)
        return first, again

    first, again = asyncio.run(scenario())
    assert again.outside == ["web_url_read"], "the outside mark must survive the follow-up"
    assert again.tools_used == ["web_url_read", "recall"]     # the whole exchange
    assert FakeClient.opened[2].resume == first.session_id


def test_a_follow_up_turn_without_its_first_waking_counts_as_having_read(brain):
    FakeClient.queue = [Session("Recorded.")]
    out = asyncio.run(wake(brain, "self-critique-record", resume_session="s9"))
    assert out.outside == ["earlier in this conversation"]


def test_the_thread_file_holds_this_wakings_reading_not_the_next_ones(brain, tmp_path):
    async def scenario():
        FakeClient.queue = [Session("Read it.", tools=(WEB,), final=result(sid="chat-1")),
                            Session("Own waking.")]
        await wake(brain, "chat", (WEB,), user_initiated=True, resume_thread=True)
        await wake(brain, "explore")

    asyncio.run(scenario())
    saved = json.loads((tmp_path / "thread.json").read_text(encoding="utf-8"))
    assert saved["session_id"] == "chat-1" and saved["outside"] == ["web_url_read"]


def test_a_resumed_chat_starts_with_what_the_thread_had_read(brain, tmp_path):
    async def scenario():
        FakeClient.queue = [Session("Read it.", tools=(WEB,), final=result(sid="chat-1")),
                            Session("Second message.", final=result(sid="chat-1"))]
        await wake(brain, "chat", (WEB,), user_initiated=True, resume_thread=True)
        return await wake(brain, "chat", user_initiated=True, resume_thread=True)

    second = asyncio.run(scenario())
    assert FakeClient.opened[1].resume == "chat-1"
    assert second.outside == ["web_url_read"]


def test_text_already_in_the_prompt_is_named_by_the_caller(brain, tmp_path):
    FakeClient.queue = [Session("Read the feed."), Session("Saw the tool's answer.")]
    out = asyncio.run(wake(brain, outside=("feed items in my prompt",)))
    assert out.outside == ["feed items in my prompt"]
    out = asyncio.run(brain.waking("task", purpose="explore", gate=gate(),
                                   system_prompt="x\n## Tool calls the owner approved (last day)\n"))
    assert out.outside == ["an approved tool's answer"]


def test_a_thread_from_before_the_record_existed_counts_as_having_read(brain, tmp_path):
    (tmp_path / "thread.json").write_text(json.dumps({
        "date": brain_mod._today(), "session_id": "old", "tokens": 10,
        "model": brain.cfg.chat_model_id}), encoding="utf-8")
    FakeClient.queue = [Session("Hello.", final=result(sid="old"))]
    out = asyncio.run(wake(brain, "chat", user_initiated=True, resume_thread=True))
    assert out.outside == ["earlier in this conversation"]


# ------------------------------------------------------------- the daily count
def test_only_freds_own_counted_wakings_use_the_daily_count(brain):
    async def scenario():
        FakeClient.queue = [Session() for _ in range(8)]
        outcomes = [await wake(brain, "chat", user_initiated=True) for _ in range(2)]
        outcomes += [await wake(brain, "reading", counted=False) for _ in range(2)]
        outcomes += [await wake(brain, "explore") for _ in range(4)]     # the limit is 3
        return outcomes

    outcomes = asyncio.run(scenario())
    assert [o.ok for o in outcomes] == [True] * 7 + [False]
    assert "budget exhausted" in outcomes[-1].error
    assert brain._budget_left() == 0 and len(FakeClient.opened) == 7     # the refused one ran nothing


def test_two_wakings_cannot_both_take_the_last_one_of_the_day(brain):
    async def scenario():
        FakeClient.queue = [Session() for _ in range(4)]
        await wake(brain, "explore")
        await wake(brain, "explore")                                    # one left
        return await asyncio.gather(wake(brain, "explore"), wake(brain, "explore"))

    last = asyncio.run(scenario())
    assert sorted(o.ok for o in last) == [False, True]


def test_the_brain_knows_whom_the_running_waking_serves(brain):
    async def scenario():
        FakeClient.queue = [Session(), Session()]
        await wake(brain, "chat", user_initiated=True)
        first = brain.serving_owner
        await wake(brain, "explore")
        return first, brain.serving_owner

    assert asyncio.run(scenario()) == (True, False)


# ------------------------------------------------------------- C-06: the login alarm
def _with_listener(brain) -> list[bool]:
    heard: list[bool] = []

    async def listener(down: bool) -> None:
        heard.append(down)

    brain.on_auth_change = listener
    return heard


@pytest.mark.parametrize("reply, final", [
    ('API Error: 401 {"type":"error","error":{"type":"authentication_error"}}',
     result(cost=0.0)),
    ("Failed to authenticate. Please run /login", result(cost=None)),
    ("authentication_error", result(cost=0.2, is_error=True)),
])
def test_a_failed_login_is_reported_and_names_the_fix(brain, monkeypatch, reply, final):
    heard = _with_listener(brain)
    FakeClient.queue = [Session(reply, final=final)]
    out = asyncio.run(wake(brain))
    assert not out.ok and "auth expired/revoked" in out.error and heard == [True]
    assert "claude /login" in out.error                       # the shared login is in use
    monkeypatch.setattr(brain_mod, "_own_login", lambda: {"CLAUDE_CODE_OAUTH_TOKEN": "x"})
    FakeClient.queue = [Session(reply, final=final)]
    out = asyncio.run(wake(brain))
    assert "own token expired" in out.error and "claude /login" not in out.error


def test_an_answer_that_quotes_the_error_is_an_answer(brain):
    heard = _with_listener(brain)
    reply = ('Your script failed with "authentication_error": the key in the request header '
             'was the old one. The log line says "Failed to authenticate".')
    FakeClient.queue = [Session(reply, final=result(cost=0.31))]
    out = asyncio.run(wake(brain, "chat", user_initiated=True))
    assert out.ok and out.text == reply
    assert heard == [False]                                    # the login is fine: say so


def test_every_finished_waking_tells_the_login_listener_it_is_up(brain):
    heard = _with_listener(brain)
    FakeClient.queue = [Session(), Session()]
    asyncio.run(wake(brain, "explore"))
    asyncio.run(wake(brain, "chat", user_initiated=True))
    assert heard == [False, False]


def test_a_second_reader_that_quotes_the_error_is_still_heard(brain):
    reply = '{"verdict": "deny", "reason": "the diff swallows authentication_error replies"}'
    FakeClient.queue = [Session(reply, final=result(cost=0.02))]
    out = asyncio.run(brain.review("proposal", system_prompt="reader"))
    assert out.ok and out.text == reply
    FakeClient.queue = [Session("authentication_error", final=result(cost=0.0))]
    assert not asyncio.run(brain.review("proposal", system_prompt="reader")).ok


def test_freds_own_login_reaches_every_cli_child(brain, monkeypatch):
    monkeypatch.setattr(brain_mod, "_own_login", lambda: {"CLAUDE_CODE_OAUTH_TOKEN": "tok"})
    FakeClient.queue = [Session(), Session('{"verdict": "ask", "reason": "x"}')]
    asyncio.run(wake(brain))
    asyncio.run(brain.review("proposal", system_prompt="reader"))
    for options in FakeClient.opened:
        assert options.env["CLAUDE_CODE_OAUTH_TOKEN"] == "tok"
        assert options.env["CLAUDE_CODE_BYPASS_ALL_PERMISSIONS"] == ""


# ------------------------------------------- audit round 2: the mark outlives a failure
def test_a_chat_waking_that_fails_leaves_its_mark_on_the_session(brain, tmp_path, monkeypatch):
    """A chat read a private file and then timed out. The file is in the session's
    transcript, the next message resumes that session, and it resumed without the mark."""
    thread = tmp_path / "thread.json"
    thread.write_text(json.dumps({
        "date": brain_mod._today(), "session_id": "s1", "tokens": 10,
        "model": brain.cfg.model_for(chat=True)[0], "outside": ["a link"]}), encoding="utf-8")

    class Dropped(FakeClient):
        async def receive_response(self):
            taint.note_private()
            raise RuntimeError("the line dropped")
            yield  # pragma: no cover - makes this an async generator

    monkeypatch.setattr(claude_agent_sdk, "ClaudeSDKClient", Dropped)
    FakeClient.queue = [Session()]
    out = asyncio.run(wake(brain, "chat", user_initiated=True, resume_thread=True))
    assert not out.ok and taint.PRIVATE in out.outside
    saved = json.loads(thread.read_text(encoding="utf-8"))
    assert saved["session_id"] == "s1" and saved["outside"] == ["a link", taint.PRIVATE]


def test_a_prompt_that_shows_a_labelled_text_starts_with_the_mark(brain):
    FakeClient.queue = [Session(), Session(), Session()]
    plain = asyncio.run(wake(brain))
    assert taint.PRIVATE not in plain.outside
    shown = asyncio.run(brain.waking(
        f"From your memory: {taint.PRIVATE_PREFIX}what the file said", purpose="explore",
        gate=gate(), system_prompt="sys"))
    assert taint.PRIVATE in shown.outside
    assert not taint.private() and taint.used() == [], \
        "cleared when the waking ends: what background code writes next is not labelled"
    in_system = asyncio.run(brain.waking(
        "task", purpose="explore", gate=gate(),
        system_prompt=f"## Waiting\n- a call [asked after reading a private file{taint.PRIVATE_LABEL}"))
    assert taint.PRIVATE in in_system.outside
