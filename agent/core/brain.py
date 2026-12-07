"""The brain: bounded Claude Agent SDK wakings.

One waking = one bounded interaction (max_turns-capped) on a fresh or same-day-resumed
session. Continuity lives in the memory layer, not in eternal transcripts. Models are
set by the owner (config: chat_model_id for his conversations, model_id for Fred's own
wakings); every waking's cost is recorded and a daily waking budget is the hard backstop.
"""
from __future__ import annotations

import asyncio
import datetime as dt
import subprocess
from dataclasses import dataclass, field, replace
from pathlib import Path
from collections.abc import Awaitable, Callable
from typing import Any

import anyio

from agent.common import paths
from agent.common.atomic import atomic_write_json, read_json
from agent.common.config import CompanionConfig
from agent.common.logging_setup import get_logger
from agent.core import taint
from agent.core.approval import Gate
from agent.core.policy import assert_waking_invariants

LOG = get_logger("companion.brain", "agent.log")

WAKING_COUNT_FILE = paths.STATE_DIR / "waking_count.json"
THREAD_FILE = paths.STATE_DIR / "thread.json"
WAKING_HARD_TIMEOUT = 600  # seconds; a hung waking must never wedge the agent

# A waking that spends every step on tools ends with no text at all. In chat that reached
# The owner as "(empty reply)" four times on 2026-11-08/09 while Fred read his own code. So a
# waking that hits its step limit with nothing written gets ONE closing turn on the same
# session, every tool denied, to say what it found and what is left.
CLOSING_PROMPT = (
    "You have used all your steps for this waking and your tools are now closed. Do not "
    "call any tool. Write your answer now, in plain text, from what you have already "
    "found: what you did, what you found, and what is left to do next.")
CLOSING_TURNS = 2       # one to answer; one spare in case it still reaches for a tool
CLOSING_TIMEOUT = 120   # seconds
REVIEW_TIMEOUT = 150    # seconds; the second reader's single call (see Brain.review)
# The SDK refuses any one message from the CLI over 1 MB by default, and a tool result that
# carries pictures (read_tweet, since 2026-11-23: up to two, about 0.7 MB each as base64)
# goes past that. Measured live: "JSON message exceeded maximum buffer size of 1048576".
MESSAGE_BUFFER_BYTES = 16 * 1024 * 1024

_patched = False


def _patch_no_window() -> None:
    """Make every SDK-spawned child windowless.

    The native claude.exe is a console-subsystem binary; under pythonw each waking
    would otherwise flash a visible console window on the desktop. anyio.open_process
    forwards creationflags, the SDK just doesn't set it — so we wrap it in-process.
    """
    global _patched
    if _patched:
        return
    original = anyio.open_process

    async def open_process_no_window(*args: Any, **kwargs: Any) -> Any:
        kwargs["creationflags"] = kwargs.get("creationflags", 0) | subprocess.CREATE_NO_WINDOW
        return await original(*args, **kwargs)

    anyio.open_process = open_process_no_window
    _patched = True


def _own_login() -> dict[str, str]:
    """Fred's own long-lived Claude token, if one is provisioned (setup wizard option 8).

    With it, Fred no longer depends on the owner's interactive login, whose refresh token
    expires every few weeks and has taken Fred down three times. Without it nothing
    changes: the CLI falls back to ~/.claude/.credentials.json as before. Read on every
    waking, so a newly stored token works without a restart. Never logged.
    """
    from agent.common import secrets_store
    try:
        token = secrets_store.get_secret(secrets_store.CLAUDE_OAUTH_TOKEN)
    except Exception as exc:  # an unreadable Locker must not stop a waking: use the shared login
        LOG.warning("own Claude token unreadable (%s); using the shared login", type(exc).__name__)
        return {}
    return {"CLAUDE_CODE_OAUTH_TOKEN": token} if token else {}


def _child_env() -> dict[str, str]:
    """Environment for every CLI child Fred starts."""
    return {
        # never inherit the machine-wide permission bypass. MUST be "" not "0":
        # the CLI is Node — any non-empty string is truthy, so "0" would ENABLE it.
        "CLAUDE_CODE_BYPASS_ALL_PERMISSIONS": "",
        # neutralize nested-session markers so a CLI spawned from inside another
        # Claude session (tests) behaves like the clean daemon environment
        "CLAUDECODE": "",
        "CLAUDE_CODE_CHILD_SESSION": "",
        "CLAUDE_CODE_ENTRYPOINT": "sdk-py",
        "CLAUDE_CODE_SESSION_ID": "",
        "CLAUDE_CODE_HOST_SESSION_ID": "",
        "CLAUDE_CODE_MESSAGING_SOCKET": "",
        "CLAUDE_CODE_MESSAGING_TOKEN": "",
        **_own_login(),  # Fred's own login, if provisioned
    }


@dataclass
class WakingResult:
    ok: bool
    text: str = ""
    session_id: str | None = None
    cost_usd: float | None = None
    error: str | None = None
    denied_tools: int = 0
    usage: dict[str, Any] = field(default_factory=dict)
    ran_out: bool = False   # hit the step limit and still wrote nothing, even after closing
    # What THIS waking read and used, copied while it still held the waking lock (taint.py,
    # context_budget.WAKING). Callers read these, never the module state: by the time a
    # caller runs again, a waking that was waiting may already have reset that state.
    outside: list[str] = field(default_factory=list)       # outside content it holds
    tools_used: list[str] = field(default_factory=list)    # every tool it called, in order
    tool_chars: dict[str, int] = field(default_factory=dict)   # characters each tool returned
    # The owner started it (a chat and its follow-up turns). Recorded with the waking, so what
    # counts against Fred's own daily energy does not depend on a list of purpose names.
    user_initiated: bool = False


def _today() -> str:
    return dt.date.today().isoformat()


def _out_of_turns(result: Any) -> bool:
    """True when the SDK stopped the waking at max_turns (not a normal finish)."""
    if result is None:
        return False
    return (getattr(result, "terminal_reason", None) == "max_turns"
            or getattr(result, "subtype", "") == "error_max_turns")


AUTH_MARKS = ("authentication_error", "Failed to authenticate")


def _login_failed(text: str, result: Any) -> bool:
    """True when the CLI's reply is its report of a failed login, not an answer.

    The CLI reports a failed login as reply text, on a request that cost nothing. Until
    2026-12-02 the two phrases alone decided: when Fred explained why a script had failed
    with "authentication_error", or quoted his own log, the answer was thrown away and
    The owner got "I can't think right now" although the login was fine. A reply the model was
    paid for is an answer, whatever words it holds.
    """
    if not any(mark in text for mark in AUTH_MARKS):
        return False
    if result is None or getattr(result, "is_error", False):
        return True
    return not getattr(result, "total_cost_usd", None)


def _context_size(usage: Any) -> int:
    """Tokens in the conversation after one model call: what the next call has to re-read."""
    if not isinstance(usage, dict):
        return 0
    return sum(int(usage.get(key, 0) or 0) for key in
               ("input_tokens", "cache_read_input_tokens", "cache_creation_input_tokens",
                "output_tokens"))


async def _converse(client_cls: Any, options: Any, prompt: str, assistant_cls: Any,
                    text_cls: Any, result_cls: Any) -> tuple[list[str], Any, int]:
    """Run one SDK exchange; return the text written, the final ResultMessage, and the size
    of the conversation after the last model call (0 when the SDK did not report it)."""
    text_parts: list[str] = []
    result = None
    context_tokens = 0
    async with client_cls(options=options) as client:
        await client.query(prompt)
        async for message in client.receive_response():
            if isinstance(message, assistant_cls):
                context_tokens = (_context_size(getattr(message, "usage", None))
                                  or context_tokens)
                for block in message.content:
                    if isinstance(block, text_cls):
                        text_parts.append(block.text)
            elif isinstance(message, result_cls):
                result = message
    return text_parts, result, context_tokens


class Brain:
    """Bounded-waking wrapper around ClaudeSDKClient."""

    def __init__(self, cfg: CompanionConfig) -> None:
        self.cfg = cfg
        _patch_no_window()
        self._lock = asyncio.Lock()  # one waking at a time, across chat + scheduled
        # True while the waking that holds the lock is one the owner started (a chat). A tool
        # that runs inside a waking reads it: what Fred schedules while talking to the owner is
        # a promise to him, not his own curiosity (runtime.wakeup_hook).
        self.serving_owner = False
        # Login-state listener (agent/core/auth_watch.py). Lives HERE because this is the
        # one place every waking passes: explore wakings go through attention.py, not the
        # runtime ledger, and those were exactly the 52 that failed unannounced.
        self.on_auth_change: Callable[[bool], Awaitable[None]] | None = None
        # None lets the SDK find the CLI it ships with (or one on PATH).
        self.cli_path = cfg.cli_path or None
        if self.cli_path and not Path(self.cli_path).is_file():
            LOG.warning("pinned cli_path missing: %s (SDK will try its own resolution)", self.cli_path)
            self.cli_path = None

    @property
    def busy(self) -> bool:
        """True while a waking is running."""
        return self._lock.locked()

    # -- daily waking budget ----------------------------------------------------
    def _budget_left(self) -> int:
        data = read_json(WAKING_COUNT_FILE, default={}) or {}
        count = data.get("count", 0) if data.get("date") == _today() else 0
        return max(0, self.cfg.daily_waking_budget - count)

    async def _report_auth(self, down: bool) -> None:
        """Hand the login state to the listener. Never allowed to break a waking."""
        if self.on_auth_change is None:
            return
        try:
            await asyncio.wait_for(self.on_auth_change(down), timeout=20)
        except Exception:  # noqa: BLE001 - an alert failing must not fail the waking
            LOG.warning("login listener failed", exc_info=True)

    def _record_waking(self) -> None:
        data = read_json(WAKING_COUNT_FILE, default={}) or {}
        count = data.get("count", 0) if data.get("date") == _today() else 0
        atomic_write_json(WAKING_COUNT_FILE, {"date": _today(), "count": count + 1})

    # -- conversation-thread persistence (same-day resume, token-capped) --------
    def _thread(self) -> dict[str, Any]:
        data = read_json(THREAD_FILE, default={}) or {}
        return data if data.get("date") == _today() else {}

    def _save_thread(self, session_id: str | None, context_tokens: int, model: str,
                     outside: list[str]) -> None:
        """Remember today's chat session and how big its conversation has grown."""
        if session_id:
            atomic_write_json(THREAD_FILE, {"date": _today(), "session_id": session_id,
                                            "tokens": context_tokens, "model": model,
                                            # what this session has read from outside so far
                                            "outside": list(outside)})

    def _mark_thread(self, outside: list[str]) -> None:
        """A waking on today's chat session ended without saving it (a timeout, an error,
        a refused request). What it read is in that session's transcript all the same, so
        the record of it must be too: the next message resumes the session (audit round 2:
        a chat that read a private file and then timed out resumed without the mark)."""
        thread = self._thread()
        if not thread.get("session_id"):
            return
        known = list(thread.get("outside") or [])
        merged = known + [name for name in outside if name not in known]
        if merged != known or "outside" not in thread:
            atomic_write_json(THREAD_FILE, {**thread, "outside": merged})

    def drop_thread(self) -> None:
        THREAD_FILE.unlink(missing_ok=True)

    def has_thread(self) -> bool:
        """True when a same-day chat session exists, ran on today's chat model, AND is still
        under the token cap (so the next resumed turn will actually reuse the transcript)."""
        t = self._thread()
        return (bool(t.get("session_id")) and t.get("model") == self.cfg.chat_model_id
                and t.get("tokens", 0) <= self.cfg.session_token_cap)

    # -- the waking -------------------------------------------------------------
    async def waking(self, prompt: str, *, purpose: str, gate: Gate,
                     system_prompt: str, tools: list[str] | None = None,
                     mcp_servers: dict[str, Any] | None = None,
                     resume_thread: bool = False, max_turns: int | None = None,
                     user_initiated: bool = False,
                     resume_session: str | None = None,
                     outside: tuple[str, ...] = (),
                     counted: bool = True,
                     result_chars: int | None = None,
                     prior: WakingResult | None = None) -> WakingResult:
        """Run one bounded SDK interaction.

        Args:
            prompt: The user/task prompt for this waking.
            purpose: Short tag for the ledger/log (e.g. 'chat', 'brief', 'research').
            gate: The deny-by-default permission gate for this waking.
            system_prompt: Full system prompt (identity blocks assembled by caller).
            tools: Built-in tools to enable ([] = none). Bash is always refused.
            mcp_servers: External/in-process MCP servers for this waking type.
            resume_thread: Continue today's conversation thread if within token cap.
            max_turns: Override the default turn bound.
            user_initiated: True for wakings the owner triggered (chat, approvals, his commands).
                These bypass the autonomous count budget — he is never refused because Fred
                spent the day exploring — and run on the chat model (cfg.model_for).
            resume_session: Continue this exact session (a follow-up turn on a waking that
                just ended, e.g. the self-critique's recording turn). Same model and system
                prompt as that waking, so its cached prefix is reused.
            outside: Outside content that is already IN the prompt (feed items, a pasted
                article), named in a few words each. Tools are noted by the gate; what the
                caller puts into the prompt only the caller knows (agent/core/taint.py).
            counted: False leaves this waking out of the daily count of autonomous wakings
                (a reading session, config free_book_reading).
            result_chars: Characters kept of one outside tool result in this waking;
                None = the usual cap (context_budget.MAX_RESULT_CHARS).
            prior: With resume_session: the result of the waking this one continues. What
                that waking read and used is carried into this one from it. Without it a
                continued session counts as having read outside content.
        """
        # The owner's conversations run on the chat model, Fred's own wakings on the waking model
        # (the design decision, 2026-11-17). The prompt names the model actually running, so
        # Fred can answer "what are you running on?" truthfully in either kind of waking.
        model, effort = self.cfg.model_for(chat=user_initiated)
        system_prompt = f"{system_prompt}\nThis waking runs on {model}, effort {effort}."
        # ONE waking at a time, and everything that belongs to one waking happens while it
        # holds the lock: the daily count, today's thread, the record of what it read and
        # used, and the copy of that record onto its result. Until 2026-12-02 the count, the
        # thread and the reset of that record ran BEFORE the lock: a chat that was still
        # waiting wiped the record of the waking that was running (a reading session then
        # looked as if it had read nothing; a skill written after outside reading looked as
        # if it had not), and two waiting chats both read the same stale thread.
        async with self._lock:
            result, login = await self._waking_locked(
                prompt, purpose=purpose, gate=gate, system_prompt=system_prompt, tools=tools,
                mcp_servers=mcp_servers, resume_thread=resume_thread, max_turns=max_turns,
                user_initiated=user_initiated, resume_session=resume_session,
                outside=outside, counted=counted, result_chars=result_chars, prior=prior,
                model=model, effort=effort)
            # The record of what this waking read is on its result now. Cleared here, so
            # that what background code writes between wakings is not labelled with it.
            taint.reset()
        result.user_initiated = user_initiated
        if login is not None:          # outside the lock: it may send a Telegram message
            await self._report_auth(login)
        return result

    async def _waking_locked(self, prompt: str, *, purpose: str, gate: Gate,
                             system_prompt: str, tools: list[str] | None,
                             mcp_servers: dict[str, Any] | None, resume_thread: bool,
                             max_turns: int | None, user_initiated: bool,
                             resume_session: str | None, outside: tuple[str, ...],
                             counted: bool, result_chars: int | None,
                             prior: WakingResult | None, model: str,
                             effort: str) -> tuple[WakingResult, bool | None]:
        """The waking itself; the caller holds the lock. Returns (result, login state to
        report: True = down, False = up, None = nothing learned)."""
        from claude_agent_sdk import (AssistantMessage, ClaudeAgentOptions, ClaudeSDKClient,
                                      HookMatcher, ResultMessage, TextBlock)

        from agent.actions.github_read import make_api_redirect
        from agent.core import context_budget, result_hooks
        from agent.core.context_budget import (make_failure_advisor, make_result_capper,
                                               reset_waking, session_savings)

        # The count budget is a runaway-loop backstop for AUTONOMOUS activity only.
        # The owner's own messages must never be refused because Fred spent the day thinking —
        # that inverts who the budget is meant to protect. Checked and counted in one step
        # (no await between), so two wakings cannot both take the last one of the day.
        # The count is of Fred's OWN wakings. Until 2026-12-02 the owner's chats were counted
        # too: on a day with 30 messages from him the count reached its limit and the
        # waking Fred had promised him ("in 20 minutes") was refused, with no word to anyone.
        if counted and not user_initiated:
            if self._budget_left() <= 0:
                LOG.warning("autonomous waking budget exhausted (%d/day) — refusing '%s'",
                            self.cfg.daily_waking_budget, purpose)
                return WakingResult(ok=False,
                                    error="daily autonomous waking budget exhausted"), None
            self._record_waking()
        self.serving_owner = user_initiated

        thread = self._thread() if resume_thread else {}
        resume_id = thread.get("session_id")
        if resume_session:
            resume_id = resume_session
        elif resume_id and thread.get("model") != model:
            LOG.info("today's thread ran on %s, this waking on %s — starting fresh session",
                     thread.get("model"), model)
            resume_id = None
            self.drop_thread()
        elif resume_id and thread.get("tokens", 0) > self.cfg.session_token_cap:
            LOG.info("thread over token cap (%s) — starting fresh session", thread.get("tokens"))
            resume_id = None
            self.drop_thread()

        env = _child_env()
        options = ClaudeAgentOptions(
            model=model,
            effort=effort,
            system_prompt=system_prompt,
            tools=tools if tools is not None else [],
            mcp_servers=mcp_servers or {},
            strict_mcp_config=True,
            permission_mode="default",
            can_use_tool=gate.can_use_tool,
            # Cap oversized tool results BEFORE they enter the context. 97% of all spend
            # is input, and a result is re-read on every later turn, so a 30k result on
            # turn 2 of a 10-turn waking costs 270k. See agent/core/context_budget.py.
            hooks={"PreToolUse": [HookMatcher(hooks=[make_api_redirect()])],
                   # the mark, the book list, then the size cap (core/result_hooks.py)
                   "PostToolUse": [HookMatcher(hooks=[result_hooks.after_tool(
                       make_result_capper(result_chars) if result_chars
                       else make_result_capper())])],
                   "PostToolUseFailure": [HookMatcher(hooks=[make_failure_advisor()])]},
            setting_sources=[],  # never inherit global bypassPermissions / user hooks
            max_turns=max_turns or self.cfg.waking_max_turns,
            cwd=str(paths.HOME),
            cli_path=self.cli_path,
            resume=resume_id,
            env=env,
            max_buffer_size=MESSAGE_BUFFER_BYTES,
        )
        assert_waking_invariants(options)

        # What has this conversation read from outside? Nothing yet, unless it continues a
        # session that had (agent/core/taint.py).
        reset_waking()
        if taint.PRIVATE_LABEL in prompt or taint.PRIVATE_LABEL in system_prompt:
            # A memory, a chat line or a tool call written after reading a file from
            # outside the project roots is shown to this waking: the mark that held when
            # it was written holds here. One place, for every kind of waking.
            outside = (*outside, taint.PRIVATE)
        if resume_session:
            # A follow-up turn on a waking that just ended: what that waking read and used
            # comes from ITS result. (It used to be whatever the module state still held.)
            carried = (list(prior.outside) if prior is not None
                       else ["earlier in this conversation"])
            taint.reset([*carried, *outside], used=list(prior.tools_used) if prior else None)
        else:
            carried = []
            if resume_id:
                # A session from before this was recorded: assume it read something.
                carried = list(thread.get("outside") or []) if "outside" in thread \
                    else ["earlier in this conversation"]
            if "## Tool calls the owner approved" in system_prompt:
                # (context.pending_approvals_text) what a tool answered is in this
                # prompt: outside content, though no tool of this waking read it.
                outside = (*outside, "an approved tool's answer")
            taint.reset([*carried, *outside])

        def trace() -> dict[str, Any]:
            """What this waking read and used so far, copied for its result."""
            return {"outside": taint.outside(), "tools_used": taint.used(),
                    "tool_chars": dict(context_budget.WAKING)}

        def failed(**fields: Any) -> WakingResult:
            """The result of a waking that did not finish, with what it had read by then."""
            seen = trace()
            if resume_thread:
                self._mark_thread(seen["outside"])
            return WakingResult(ok=False, **seen, **fields)

        text_parts: list[str] = []
        result: ResultMessage | None = None
        closing: ResultMessage | None = None
        context_tokens = 0
        sdk = (AssistantMessage, TextBlock, ResultMessage)
        LOG.info("waking start purpose=%s resume=%s", purpose, bool(resume_id))
        try:
            async with asyncio.timeout(WAKING_HARD_TIMEOUT):
                text_parts, result, context_tokens = await _converse(
                    ClaudeSDKClient, options, prompt, *sdk)
            if not "".join(text_parts).strip() and _out_of_turns(result) and result.session_id:
                closing_parts, closing, closing_context = await self._close_out(
                    ClaudeSDKClient, options, result.session_id, purpose, sdk)
                text_parts += closing_parts
                context_tokens = closing_context or context_tokens
        except TimeoutError:
            LOG.error("waking '%s' hit the %ds hard timeout", purpose, WAKING_HARD_TIMEOUT)
            return failed(denied_tools=gate.denied_count,
                          error=f"waking timed out after {WAKING_HARD_TIMEOUT}s"), None
        except Exception as e:  # noqa: BLE001 - one waking failing must never kill the agent
            LOG.exception("waking '%s' failed", purpose)
            return failed(denied_tools=gate.denied_count,
                          error=f"{type(e).__name__}: {e}"), None

        joined = "\n".join(text_parts)
        if _login_failed(joined, result):
            # With its own token stored the CLI ignores the shared login, so 'claude /login'
            # cannot help then: name only the fix that will work.
            if env.get("CLAUDE_CODE_OAUTH_TOKEN"):
                fix = "Fred's own token expired or was revoked: run the setup wizard with --claude-token"
            else:
                fix = "lasting fix: run the setup wizard with --claude-token; quick fix: 'claude /login'"
            LOG.error("CLI auth failure — %s", fix)
            return failed(error=f"Claude CLI auth expired/revoked — {fix}. "
                                "I recover on my own after."), True
        if joined.startswith("API Error: ") and not (result and result.total_cost_usd):
            # The CLI reports a refused request as reply text, at zero cost. 2026-11-17: a CLI
            # too old for the configured model said so this way, and the chat path would have
            # sent it to the owner as Fred's answer and journalled it as something Fred said.
            LOG.error("waking '%s' refused by the API: %s", purpose, joined[:300])
            return failed(error=joined[:300]), None

        usage: dict[str, Any] = {}
        cost = None
        session_id = None
        if result is not None:
            cost = result.total_cost_usd
            session_id = result.session_id
            usage = dict(result.usage or {})
        if closing is not None:  # the closing turn is part of this waking's bill
            cost = (cost or 0.0) + (closing.total_cost_usd or 0.0)
            session_id = closing.session_id or session_id
            for key in ("input_tokens", "cache_read_input_tokens",
                        "cache_creation_input_tokens", "output_tokens"):
                usage[key] = (int(usage.get(key, 0) or 0)
                              + int((closing.usage or {}).get(key, 0) or 0))
        # Include cache tokens: on a resumed session almost the whole transcript is
        # billed as cache reads, so input+output alone undercounts context ~10x and the
        # session_token_cap would never trigger.
        eff_input = (int(usage.get("input_tokens", 0) or 0)
                     + int(usage.get("cache_read_input_tokens", 0) or 0)
                     + int(usage.get("cache_creation_input_tokens", 0) or 0))
        # Normalize input_tokens to include cache so every downstream ledger site
        # (which reads usage["input_tokens"]) counts the true context size.
        usage = dict(usage)
        usage["input_tokens"] = eff_input
        # Turns are the multiplier on every token in context; without them the ledger
        # cannot distinguish "read something huge" from "took many small steps".
        usage["num_turns"] = sum(int(getattr(r, "num_turns", 0) or 0)
                                 for r in (result, closing) if r is not None)
        tokens = eff_input + int(usage.get("output_tokens", 0) or 0)
        seen = trace()
        if resume_thread:
            # The cap is about how big the conversation has grown, so store its SIZE. Until
            # 2026-11-22 this stored the running sum of billed tokens, which counts the same
            # context once per step: one message with five tool calls "used" 130,000 against
            # a 60,000 cap, so the thread was dropped after nearly every message (44 times in
            # three weeks) and Fred met each follow-up with no memory of the last exchange.
            if not context_tokens:   # an SDK that reports no per-call usage: the average
                context_tokens = tokens // max(1, usage["num_turns"])
            self._save_thread(session_id, context_tokens, model, seen["outside"])
        LOG.info("waking done purpose=%s model=%s cost=%s tokens=%s turns=%s denied=%d | %s",
                 purpose, model, cost, tokens, usage["num_turns"], gate.denied_count,
                 session_savings())
        text = "\n".join(text_parts).strip()
        return WakingResult(ok=True, text=text, session_id=session_id,
                            cost_usd=cost, usage=usage, denied_tools=gate.denied_count,
                            ran_out=not text and _out_of_turns(result), **seen), False

    async def review(self, prompt: str, *, system_prompt: str) -> WakingResult:
        """One tool-free call on the reviewer model: the second reader of a proposal.

        Deliberately NOT under the waking lock: a proposal is made from inside a running
        waking (the propose_change tool), which holds that lock until it ends, and the
        reader must answer before the card is sent. It cannot interfere: no tools, no MCP
        servers, a gate that allows nothing, one turn, its own fresh session, and it
        touches neither the chat thread nor the outside-content tracker.
        """
        from claude_agent_sdk import (AssistantMessage, ClaudeAgentOptions, ClaudeSDKClient,
                                      ResultMessage, TextBlock)
        options = ClaudeAgentOptions(
            model=self.cfg.reviewer_model_id, effort=self.cfg.reviewer_effort,
            system_prompt=system_prompt, tools=[], mcp_servers={}, strict_mcp_config=True,
            permission_mode="default", can_use_tool=Gate().can_use_tool, setting_sources=[],
            max_turns=1, cwd=str(paths.HOME), cli_path=self.cli_path, env=_child_env())
        assert_waking_invariants(options)
        LOG.info("review start model=%s", self.cfg.reviewer_model_id)
        try:
            async with asyncio.timeout(REVIEW_TIMEOUT):
                parts, result, _ = await _converse(ClaudeSDKClient, options, prompt,
                                                   AssistantMessage, TextBlock, ResultMessage)
        except TimeoutError:
            return WakingResult(ok=False, error=f"review timed out after {REVIEW_TIMEOUT}s")
        except Exception as e:  # noqa: BLE001 - a failed review must never fail the proposal
            LOG.exception("review failed")
            return WakingResult(ok=False, error=f"{type(e).__name__}: {e}")
        text = "\n".join(parts).strip()
        cost = result.total_cost_usd if result is not None else None
        if not text or _login_failed(text, result) or (text.startswith("API Error: ")
                                                       and not cost):
            return WakingResult(ok=False, error=text[:200] or "the reviewer wrote nothing")
        usage = dict((result.usage if result is not None else None) or {})
        LOG.info("review done model=%s cost=%s", self.cfg.reviewer_model_id, cost)
        return WakingResult(ok=True, text=text, cost_usd=cost, usage=usage)

    async def _close_out(self, client_cls: Any, options: Any, session_id: str, purpose: str,
                         sdk: tuple[Any, Any, Any]) -> tuple[list[str], Any, int]:
        """One tool-free closing turn on the same session, after a waking ran out of steps.

        Same system prompt and servers (the transcript holds their tool calls, and an
        identical prefix stays cached), but a fresh Gate() that allows nothing. Its failure
        never costs the main waking: the caller still gets ran_out and says so honestly.
        """
        closing_options = replace(options, resume=session_id, max_turns=CLOSING_TURNS,
                                  can_use_tool=Gate().can_use_tool)
        assert_waking_invariants(closing_options)
        LOG.info("waking '%s' ran out of steps with nothing written: one closing turn, no tools",
                 purpose)
        try:
            async with asyncio.timeout(CLOSING_TIMEOUT):
                parts, closing, context_tokens = await _converse(
                    client_cls, closing_options, CLOSING_PROMPT, *sdk)
        except Exception:  # noqa: BLE001 - the main waking's result must survive this
            LOG.warning("closing turn for '%s' failed", purpose, exc_info=True)
            return [], None, 0
        LOG.info("closing turn for '%s': %s", purpose,
                 "answered" if "".join(parts).strip() else "still nothing written")
        return parts, closing, context_tokens
