"""Answering the owner: one message in, one reply out, and everything that belongs to that.

Until 2026-12-02 this lived inside runtime.mount_components as five nested functions that
shared the start-up function's local variables. Nothing could run them in a test, so the
tests read their source text instead, and faults in the wiring stayed green: a server
attached to a chat without the gate knowing (C-07), follow-up turns charged to Fred
(C-09), a follow-up turn that lost what the first one had read (C-02). The Gemini review
of that day named this the first piece to take out (CD-01). It is the same code, as a
class whose parts are handed to it, so a test can give it a fake brain and watch what it
asks for.

What happens to one message:
1. The approval gate reads it BEFORE the brain (read_approval): approving is the owner's
   channel, never the model's.
2. chat(): the prompt with memory, the servers this message needs (capabilities.route_chat:
   what is attached is what the gate knows), the marks for outside text already in the
   prompt, one waking on the chat model.
3. A server Fred asked for in his reply is attached at once, for one more turn
   (continue_with_requested).
4. A reply that admits a check was not made gets one more turn to make it (check_first).
5. At boot, a message that never got its answer is answered once (unanswered,
   answer_unanswered).
"""
from __future__ import annotations

import time
from collections.abc import Awaitable, Callable
from typing import Any

from agent.common.config import CompanionConfig
from agent.common.logging_setup import get_logger
from agent.core import capabilities, check_first, pending, taint
from agent.core.approval import Broker, Gate, TextOutcome, read_intent
from agent.core.brain import WakingResult
from agent.core.companion_tools import (CHAT_TOOL_NAMES, GITHUB_TOOL_NAMES,
                                        HISTORY_TOOL_NAMES, PC_TOOL_NAMES, WRITE_TOOL_NAMES)
from agent.interfaces.telegram_io import FILE_NOTE, merge_messages
from agent.memory import context
from agent.memory.episodic import Journal

LOG = get_logger("companion.chat", "agent.log")

UNANSWERED_KEY = "unanswered_tried"     # id of the message boot last tried to answer
UNANSWERED_HOURS = 24                   # older than this, an unanswered message is left alone
INBOX_KEY = "telegram_inbox"            # kv: messages Telegram took in that still wait
# Chat gets the same reach as an autonomous waking (PC, web, books): anything less means
# "read X for me" fails in conversation while working when Fred acts alone, a split that
# already bit us once.
CHAT_ALLOWLIST: frozenset[str] = (
    CHAT_TOOL_NAMES | PC_TOOL_NAMES | WRITE_TOOL_NAMES | HISTORY_TOOL_NAMES
    | GITHUB_TOOL_NAMES)

SendCard = Callable[..., Awaitable[Any]]
Send = Callable[[str], Awaitable[Any]]


class ChatHandler:
    """Answers the owner's messages.

    Args:
        brain: Fred's brain.
        journal: The journal (memory, the conversation table).
        cfg: Settings.
        broker: The approval broker (it reads every message first).
        capability_requests: Servers Fred asked for (pending.CapabilityRequests).
        ledger: Records a waking (runtime.ledger).
        send_card: Sends the owner a message with buttons.
        send_to_owner: Sends the owner a plain message.
        companion_server: Fred's own tool server (set by the runtime once it is built).
    """

    def __init__(self, *, brain: Any, journal: Journal, cfg: CompanionConfig, broker: Broker,
                 capability_requests: Any, ledger: Callable[[str, WakingResult], None],
                 send_card: SendCard, send_to_owner: Send,
                 companion_server: Any = None) -> None:
        self.brain, self.journal, self.cfg, self.broker = brain, journal, cfg, broker
        self.capability_requests, self.ledger = capability_requests, ledger
        self.send_card, self.send_to_owner = send_card, send_to_owner
        self.companion_server = companion_server

    # ------------------------------------------------------------------ approvals first
    async def read_approval(self, text: str, reply_card: str | None
                            ) -> tuple[str | None, TextOutcome | None]:
        """The approval gate reads every message BEFORE the brain: approving is the owner's
        channel, never the model's. Returns (what is still meant for Fred, what the gate did).

        2026-11-22: for three weeks every approval the owner typed missed the one exact form the
        gate knew, reached Fred as chat, and Fred answered as if it had worked.
        """
        outcome = await self.broker.maybe_handle_text(text, reply_card=reply_card)
        if outcome is None:
            return text, None
        if not outcome.rest:
            return None, outcome
        if outcome.approved:
            note = ("[The approval gate has just carried out the owner's approval of: "
                    f"{'; '.join(outcome.approved)}. The rest of his message follows.]")
        else:
            note = ("[the owner wrote about a proposal of yours. The approval gate showed him its "
                    "buttons; NOTHING is decided yet, and only his tap decides it. The rest "
                    "of his message follows.]")
        return f"{note}\n{outcome.rest}", outcome

    async def pre_message(self, text: str, reply_card: str | None) -> str | None:
        """Telegram: answer an approval at once, even while a waking is running. reply_card
        is the proposal whose card this message replies to (Telegram's reply), if any.

        Fails closed. If the gate breaks on a message that reads as a decision, that message
        must not go on to Fred as chat (he would have to tell the owner nothing happened while
        something may have); the owner is told to use the buttons instead.
        """
        try:
            rest, outcome = await self.read_approval(text, reply_card)
        except Exception:  # noqa: BLE001 - the gate must never take the chat down with it
            LOG.exception("approval gate failed")
            if read_intent(text, ()) is None:
                return text                    # not about a proposal: the conversation goes on
            await self.send_to_owner("The approval gate hit an error and did nothing with "
                                     "that. Please use the buttons on the card.")
            return None
        if outcome is not None:
            try:
                await self.send_card(outcome.reply, outcome.buttons)
                waiting = self.broker.reminder() if outcome.acted else None
                if waiting is not None:        # he decided one; show what else waits
                    await self.send_card(*waiting)
            except Exception:  # noqa: BLE001 - the decision stands even if the reply is lost
                LOG.exception("the gate's reply could not be sent")
        return rest

    async def on_message(self, text: str) -> str:
        """The local pipe. No card exists there to reply to, so words never decide: the
        gate answers with what is waiting, to be tapped on Telegram, and anything else is
        conversation."""
        rest, outcome = await self.read_approval(text, None)
        if outcome is None:
            return await self.chat(text)
        return outcome.reply if rest is None else f"{outcome.reply}\n\n{await self.chat(rest)}"

    # ------------------------------------------------------------------ one more turn with a server
    async def continue_with_requested(
            self, result: Any, servers: dict[str, Any], read_only: frozenset[str], *,
            purpose: str, allowlist: frozenset[str], system: str, max_turns: int | None = None,
            user_initiated: bool = False, resume_thread: bool = False,
    ) -> tuple[Any, dict[str, Any], frozenset[str]]:
        """A server Fred asked for during a waking is attached at once, for one more turn.

        "It will be there next time" meant the owner had to write again, and a waking Fred had
        scheduled never got it at all (2026-11-28). Only one further turn: a request made
        inside it waits for the next waking, as before.
        """
        asked = [s for s in self.capability_requests.pop_all() if s not in servers]
        if not asked:
            return result, servers, read_only
        if not (result.ok and result.session_id):
            for name in asked:      # the waking failed: keep the request for the next one
                self.capability_requests.add(name, "carried over")
            return result, servers, read_only
        more = capabilities.route("", requested=asked)
        servers = {**servers, **more}
        read_only = read_only | frozenset(more)
        again = await self.brain.waking(
            "(A note from your own code, not from the owner.) You asked for "
            f"{', '.join(asked)}: attached now. Carry on with what you needed it for, then "
            "write your final reply. It replaces the reply you just wrote, so make it "
            "complete.",
            purpose=f"{purpose}-tools",
            gate=Gate(allowlist=allowlist, read_only_servers=read_only),
            system_prompt=system, tools=[], mcp_servers=servers,
            resume_thread=resume_thread, resume_session=result.session_id, prior=result,
            max_turns=max_turns, user_initiated=user_initiated)
        self.ledger(f"{purpose}-tools", again)
        return (again if again.ok and again.text else result), servers, read_only

    # ------------------------------------------------------------------ the answer
    def marks_in(self, text: str, prompt: str) -> list[str]:
        """Outside text that is already in this prompt (a paste, a link, an observed event
        in the memory snippet, a clipped long message in the conversation window): a skill
        written in this conversation then needs the owner's tap (selfmod/skills.py)."""
        in_prompt: list[str] = []
        if len(text) > 1500 or "characters cut…]" in prompt:
            in_prompt.append("a long message")
        if any(mark in prompt for mark in ("http://", "https://", "www.")):
            in_prompt.append("a link in the conversation")
        if "|web-observed]" in prompt or "|mail-observed]" in prompt:
            in_prompt.append("observed content in my memory")
        if taint.PRIVATE_LABEL in prompt:
            # a memory stored after reading a file outside the project roots: the mark
            # that held then holds for this conversation too
            in_prompt.append(taint.PRIVATE)
        if FILE_NOTE in prompt:       # (telegram_io) he may have forwarded anyone's file
            in_prompt.append("a file the owner sent")
        return in_prompt

    async def chat(self, text: str, *, unanswered_since: float | None = None) -> str:
        """Answer one message from the owner. unanswered_since: the message is already in the
        conversation table from before a restart and is being answered now (boot)."""
        ask = text
        if unanswered_since is not None:
            sent = time.strftime("%a %H:%M", time.localtime(unanswered_since))
            ask = ("[From your own code, not from the owner: you were restarted before you "
                   f"answered his last message, sent {sent}. Answer it now. Here it is "
                   f"again, in full.]\n{text}")
        prompt = context.build_prompt_with_memory(self.journal, ask,
                                                  resumed_thread=self.brain.has_thread())
        # After the prompt is built (its conversation window must not hold this message
        # twice) and before the waking, so the message is kept even if the waking fails.
        if unanswered_since is None:
            self.journal.record_turn("owner", text)
        # Cheap Python picks which of the owner's 30+ MCP servers this message needs; core
        # servers (web, books) always ride along. Read-only tools on any routed server are
        # allowed automatically — writes still need a Class B proposal.
        # (capabilities.route_chat: what it returns is both what is attached and what the
        # gate knows.)
        routed = capabilities.route_chat(text, requested=self.capability_requests.pop_all())
        chat_servers: dict[str, Any] = {"companion": self.companion_server, **routed}
        in_prompt = self.marks_in(text, prompt)
        # Built once: the check turn below must reuse the exact prompt (cached prefix).
        chat_system = context.build_system_prompt(self.cfg, purpose="conversation with the owner",
                                                  journal=self.journal)
        result = await self.brain.waking(
            # Chat also gets read-only PC access, so "look at X on my machine" works in
            # conversation — still path-jailed, argv-allowlisted, and write-free.
            prompt, purpose="chat",
            gate=Gate(allowlist=CHAT_ALLOWLIST, read_only_servers=frozenset(routed)),
            system_prompt=chat_system,
            tools=[], mcp_servers=chat_servers, resume_thread=True,
            user_initiated=True,  # the owner is never refused for budget reasons
            outside=tuple(in_prompt))
        self.ledger("chat", result)
        if not result.ok:
            return f"(waking failed: {result.error})"
        # A server he asked for in this reply is attached now, not "next time".
        result, chat_servers, routed_now = await self.continue_with_requested(
            result, chat_servers, frozenset(routed), purpose="chat",
            allowlist=CHAT_ALLOWLIST, system=chat_system, user_initiated=True,
            resume_thread=True)
        # Never the bare "(empty reply)" again: say what happened (brain.py closes out a
        # waking that ran out of steps, so this is the rare case where even that failed).
        reply = result.text or (
            "(I used all my steps on tool calls and ran out before writing an answer. Nothing "
            "was changed. Ask me again in a narrower way, or tell me to do it in my own wakings.)"
            if result.ran_out else "(I finished without writing anything. Please ask again.)")
        # A reply that admits a check was not made, offers to make one, or says something
        # does not exist with no search behind it gets ONE more turn: check and rewrite, or
        # KEEP (agent/core/check_first.py; Design decision, 2026-11-23, after the second Fable reply).
        private = taint.held(result)
        unchecked = check_first.reason(result.text, result.tools_used) if result.text else None
        if unchecked and result.session_id:
            LOG.info("check-first: %s in the reply (%s); one more turn to check",
                     unchecked[0], unchecked[1][:80])
            again = await self.brain.waking(
                check_first.prompt(*unchecked), purpose="chat-check",
                gate=Gate(allowlist=CHAT_ALLOWLIST, read_only_servers=routed_now),
                system_prompt=chat_system, tools=[], mcp_servers=chat_servers,
                resume_thread=True, resume_session=result.session_id, prior=result,
                max_turns=check_first.TURNS, user_initiated=True)
            self.ledger("chat-check", again)
            why_kept = check_first.kept(again.text) if again.ok and again.text else None
            if again.ok and again.text and why_kept is None:
                reply = again.text
                LOG.info("check-first: reply rewritten after the check")
            else:
                # Over the whole exchange: "I don't recognise X, let me look it up" before
                # a search is honest, and KEEP after it is not a skipped check.
                looked = check_first.searched(again.tools_used or result.tools_used)
                LOG.info("check-first: first reply kept (%s; looked something up: %s)",
                         why_kept if why_kept is not None else (again.error or "no text"),
                         looked)
                if why_kept is not None and not looked:
                    self.journal.record(
                        "fact", f"My reply to the owner {check_first.WHY[unchecked[0]]}"
                        f" (\"{unchecked[1]}\"), and when my code asked me to check first I "
                        f"kept it without any lookup. My reason: {why_kept or 'none given'}",
                        provenance="self-inferred", tags="check-first,failure",
                        private=taint.held(result) or taint.held(again))
            private = private or taint.held(again)
        # What Fred wrote while he held a file from outside the project roots keeps the
        # label: the exchange in memory, and his reply in the conversation window.
        self.journal.record("exchange", f"the owner: {text[:400]} | Me: {reply[:400]}",
                            provenance="user-said", tags="chat", private=private)
        # in full: the next session's conversation window
        self.journal.record_turn("fred", reply, private=private)
        return reply

    # ------------------------------------------------------------------ after a restart
    def unanswered(self) -> tuple[str, float] | None:
        """At boot: the owner's message that never got its answer, as (text, when), or None.

        The last process stopped while answering it (2026-12-01: a restart to load merged
        code was requested at 09:04:59, his message came at 09:05:03, the process stopped at
        09:05:07, and the message stayed unanswered for good), or it was still waiting in
        Telegram's inbox when the process was killed. The message is marked as tried BEFORE
        it is returned: one that takes the process down with it is tried once, not at every
        boot.
        """
        conn = self.journal.conn
        left = pending.kv_get(conn, INBOX_KEY)
        if isinstance(left, dict) and left.get("items") \
                and time.time() - float(left.get("ts") or 0) < UNANSWERED_HOURS * 3600:
            # Messages the last process had taken in but not yet passed to the brain: they
            # become his last message, which the check below answers.
            self.journal.record_turn("owner", merge_messages([str(m) for m in left["items"]]))
        pending.kv_set(conn, INBOX_KEY, None)
        last = conn.execute("SELECT id, ts, role, text FROM conversation "
                            "ORDER BY ts DESC, id DESC LIMIT 1").fetchone()
        if (last is None or last["role"] != "owner"
                or time.time() - last["ts"] >= UNANSWERED_HOURS * 3600):
            return None
        tried = conn.execute("SELECT value FROM kv WHERE key=?", (UNANSWERED_KEY,)).fetchone()
        if tried is not None and tried["value"] == str(last["id"]):
            return None
        with conn:
            conn.execute("INSERT INTO kv(key,value) VALUES(?,?) ON CONFLICT(key) DO UPDATE "
                         "SET value=?", (UNANSWERED_KEY, str(last["id"]), str(last["id"])))
        return str(last["text"]), float(last["ts"])

    async def answer_unanswered(self, text: str, since: float) -> None:
        """Answer a message from before the restart and say that a restart happened."""
        LOG.info("answering the owner's message from before the restart (%s)",
                 time.strftime("%H:%M", time.localtime(since)))
        try:
            reply = await self.chat(text, unanswered_since=since)
        except Exception:  # noqa: BLE001 - boot goes on without it
            LOG.exception("the unanswered message could not be answered")
            return
        await self.send_to_owner(
            "(I was restarted before I answered your message from "
            f"{time.strftime('%H:%M', time.localtime(since))}. Here is the "
            f"answer.)\n\n{reply}")
