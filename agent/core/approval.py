"""[PROTECTED] The approval gate: deny-by-default tool gating + the Class B broker.

Two layers live here:

1. `Gate` — the SDK `can_use_tool` callback. Pure allow/deny against a per-waking
   allowlist; everything else is denied with a pointer to `propose_change`. The brain
   never gets an un-gated tool.

2. `Broker` — typed ACTION SPECS for Class B changes. The brain proposes a change
   (kind + payload + evidence); the spec is persisted in SQLite and a Telegram card
   with Approve/Deny buttons goes to the owner. Approval executes the spec via a
   deterministic Python executor — never by resuming a live tool call — so approvals
   survive agent restarts. The owner answers with a tap on the card or a plain word
   ("approve", "confirm", "deny"); this code reads his message before the model does, so
   the model can neither approve its own proposal nor claim that one was approved.

This file is in the CompanionGuard golden manifest: the agent cannot modify it, and
healthcheck restores it within 5 minutes if anything else does.
"""
from __future__ import annotations

import asyncio
import json
import re
import sqlite3
import time
import uuid
from collections.abc import Awaitable, Callable, Collection
from dataclasses import dataclass, field
from typing import Any

from claude_agent_sdk import PermissionResultAllow, PermissionResultDeny, ToolPermissionContext

from agent.common.logging_setup import get_logger
from agent.core import taint

LOG = get_logger("companion.gate", "agent.log")

# How the owner answers a proposal (his decision, 2026-11-22): a tap on the card's buttons, or
# a plain word such as "approve" or "confirm". Until then every kind needed a typed
# `CONFIRM <id>` in exactly that form. In three weeks all seven approvals he wrote ("I
# approve all", "Confirm 08de6304" with a phone's capital C, "I confirm and approve")
# missed it and went to the model as chat, which twice told him the change was running.
# 40 of 44 proposals expired; none of Fred's five code changes ever merged.
#
# What words may do was narrowed the same day, after two audit rounds broke looser versions
# ("Ok, I'll check it tomorrow" published a post; "Cancel my alarm" denied a code change; a
# pasted "Confirmed. Binance lists XYZ" merged one; and Fred itself could stage "the first
# message after the card" by asking a question and then posting a card quietly):
#   - A TAP always decides. The button and its label are this gate's, not Fred's.
#   - WORDS decide only when the owner sends them as a Telegram reply TO THE CARD, the whole
#     message is the decision ("approve", "I confirm and approve", "deny, it breaks X"),
#     nothing in it is doubtful, and the proposal is not a public post.
#   - Anything else that reads as a decision ("approve" typed on its own, "I approve all",
#     a named id, "approve, but ...", a bare "ok" in reply to a card) gets the buttons back,
#     with this gate's own description of each proposal. It never guesses, never executes.
#   - Everything that is not clearly a decision is conversation and goes to Fred.
APPROVAL_TTL_SECONDS = 48 * 3600
# Work that took Fred a waking to prepare waits a week, not two days.
TTL_BY_KIND: dict[str, int] = {"code_change": 7 * 86400, "activate_skill": 7 * 86400,
                               "update_policy": 7 * 86400, "keep_skill": 7 * 86400}
# Unanswered proposals of the same kind that may queue before Fred must stop and wait.
MAX_PENDING_PER_KIND = 2
# A public post, and (the design decision, 2026-11-28) one call of a write-type tool on one of
# his MCP servers (agent/actions/tool_call.py): approved by a tap only, never by words, and
# never as part of "Approve all". The tool call's whole input is on its card; what he
# cannot read in full is refused before a card exists.
IRREVERSIBLE_KINDS: frozenset[str] = frozenset({"send_x_post", "use_tool"})
# A kind that is approved ON ITS CARD only. A list of waiting proposals names each one in
# a few words; for a tool call those words cannot hold the input, and two calls of one tool
# read alike (audit, 2026-11-28: "Approve 2" in a list ran a DELETE the list never showed).
# In a list such a proposal gets "Show", which sends its card again, with its buttons.
CARD_ONLY_KINDS: frozenset[str] = frozenset({"use_tool"})
EVIDENCE_ON_CARD_CHARS = 300
# What approving sets in motion, in the gate's own words (Fred's text on a card may not say).
CARD_CONSEQUENCE: dict[str, str] = {
    "code_change": "Approving runs Fred's new code on your PC: its tests first, then live.",
    "activate_skill": "Approving adds this text to Fred's standing instructions.",
    "update_policy": "Approving replaces Fred's POLICY rules with this text.",
    "send_x_post": "Approving publishes this on your X account.",
    "use_tool": "Approving runs this one tool call on your PC, once, exactly as shown.",
    "keep_skill": "Approving keeps this skill on. Denying switches it off; it stays a draft.",
}
CARD_HAS_OWN_WHY: frozenset[str] = frozenset({"code_change"})   # its card states the why

# Two more decisions of the owner's, 2026-11-22 (IMPLEMENTATION_QUEUE.md D1 and D2).
#
# D1. A kind listed here takes effect AT ONCE, without his approval, and he gets one message
# with an Undo button. Only skills: a skill is text Fred follows, not code, and 15 of 15
# skill approvals had expired unread. It goes on by itself only when ALL of this holds:
#   - its enricher found nothing that holds it back (spec["hold"] is empty; for skills see
#     selfmod/skills.py: the text checks, where the text came from, the daily limit),
#   - the second reader said allow, and has passed its exam in its current form,
#   - an undoer is registered for the kind.
# Otherwise it is an ordinary card and waits for his tap, with the reason printed on it.
# Never add a kind here that cannot be undone, runs code, or reaches outside Fred.
APPLY_NOW_KINDS: frozenset[str] = frozenset({"activate_skill"})
APPLIED_NOTE: dict[str, str] = {
    "activate_skill": "📘 Fred switched on a skill for himself: '{name}'. No approval was "
                      "needed (your rule since 22 Nov).",
}
UNDONE_BY_OWNER = "undone by the owner"
#
# D2. A second reader (selfmod/reviewer.py: a separate model call, fresh context, no tools)
# reads every proposal before its card is sent. ADVICE ONLY: its sentence is printed on the
# card and stored with the proposal; it never approves, denies or blocks anything the owner is
# asked about. Its one effect is the D1 condition above, which can only send a skill to
# The owner instead of switching it on.
MAX_REVIEWS_PER_DAY = 12       # second readings in 24 hours; beyond it, cards carry none
ADVICE: dict[str, str] = {"allow": "sees no problem", "deny": "advises against",
                          "ask": "is unsure"}
ADVICE_CHARS = 240

Executor = Callable[[dict[str, Any]], Awaitable[str]]
Buttons = list[list[tuple[str, str]]]            # rows of (label, callback data)
# (card text, buttons, id of the proposal this card asks about or None)
SendCard = Callable[[str, "Buttons | None", "str | None"], Awaitable[bool]]
OnDenied = Callable[[sqlite3.Row, str], Awaitable[None]]   # (proposal, the owner's reason)
# (kind, frozen payload, Fred's evidence) -> {"verdict": allow|deny|ask, "reason": str,
# "tested": bool} or None when no reading could be had.
Reviewer = Callable[[str, dict[str, Any], str], Awaitable["dict[str, Any] | None"]]
# Enricher: given the proposed payload, return (extra_card_text, frozen_payload).
# Used to snapshot content (e.g. a skill body + its hash) into the spec at propose time
# and show it on the card, so approval binds to exact content, not a mutable name.
Enricher = Callable[[dict[str, Any]], tuple[str, dict[str, Any]]]


class Gate:
    """Deny-by-default permission gate handed to the SDK as `can_use_tool`.

    Two ways a tool may be allowed:
    1. It is named in `allowlist` (the explicit, always-safe set).
    2. `read_only_servers` is set, the tool belongs to one of those servers AND it is on
       the reviewed list of read tools of that server (agent/core/read_tools.py; until
       2026-11-28 a name that did not look like a write was enough). Reads flow; anything
       else on those servers runs after the owner's tap on a card (kind use_tool).
    """

    def __init__(self, allowlist: frozenset[str] = frozenset(),
                 read_only_servers: frozenset[str] = frozenset(),
                 adjust: dict[str, Callable[[dict[str, Any]], dict[str, Any] | str]]
                 | None = None) -> None:
        self.allowlist = allowlist
        self.read_only_servers = read_only_servers
        # tool name -> rule for a tool this waking allows: the rule returns the input to
        # run with (it may narrow it), or a sentence that refuses the call. A reading
        # session uses it so that book_convert cannot use paid OCR there.
        # The rules that hold in every waking come first (capabilities.INPUT_RULES).
        # A waking's own rule for a tool does not replace the rule that holds in every
        # waking: both apply, the general one first (a reading session narrows
        # book_convert, and the path of the book is still checked).
        from agent.core.capabilities import INPUT_RULES, _both
        self.adjust = dict(INPUT_RULES)
        for name, rule in (adjust or {}).items():
            self.adjust[name] = _both(INPUT_RULES[name], rule) if name in INPUT_RULES else rule
        self.denied_count = 0

    def _allow(self, tool_name: str, tool_input: dict[str, Any],
               how: str) -> PermissionResultAllow | PermissionResultDeny:
        # The carry-out guard (capabilities.carries_out, 2026-12-02): once a conversation
        # holds a file from outside Fred's two project roots, a tool that sends text to an
        # address outside the PC is refused, whatever list it is on. One call of it can
        # still run after the owner's tap on a card (ask_to_use_tool).
        from agent.core.capabilities import private_refusal
        refusal = private_refusal(tool_name) if taint.private() else ""
        if refusal:
            self.denied_count += 1
            LOG.warning("gate DENY %s (a file from outside the project roots was read in "
                        "this conversation)", tool_name)
            return PermissionResultDeny(message=refusal)
        rule = self.adjust.get(tool_name)
        if rule is not None:
            ruled = rule(dict(tool_input))
            if isinstance(ruled, str):
                self.denied_count += 1
                LOG.warning("gate DENY %s (this waking's rule: %s)", tool_name, ruled[:80])
                return PermissionResultDeny(message=ruled)
            # The rule may itself have read a path of the wide zone (capabilities.path_rule):
            # the mark it set holds for this very call too.
            refusal = private_refusal(tool_name) if taint.private() else ""
            if refusal:
                self.denied_count += 1
                return PermissionResultDeny(message=refusal)
            taint.note(tool_name)
            LOG.info("gate ALLOW %s%s, input narrowed by this waking's rule", tool_name, how)
            return PermissionResultAllow(updated_input=ruled)
        taint.note(tool_name)   # did this bring outside content into the conversation?
        LOG.info("gate ALLOW %s%s", tool_name, how)
        return PermissionResultAllow()

    def _read_allowed(self, tool_name: str) -> bool:
        if not self.read_only_servers or not tool_name.startswith("mcp__"):
            return False
        parts = tool_name.split("__")
        if len(parts) < 3 or parts[1] not in self.read_only_servers:
            return False
        from agent.core.capabilities import is_safe_tool
        return is_safe_tool(tool_name)

    async def can_use_tool(self, tool_name: str, tool_input: dict[str, Any],
                           context: ToolPermissionContext) -> PermissionResultAllow | PermissionResultDeny:
        if tool_name in self.allowlist:
            return self._allow(tool_name, tool_input, "")
        if self._read_allowed(tool_name):
            return self._allow(tool_name, tool_input, " (read-only tool on routed server)")
        self.denied_count += 1
        LOG.warning("gate DENY %s input_keys=%s", tool_name, sorted(tool_input.keys()))
        hint = ("If this action matters, propose it as a Class B change via the "
                "propose_change tool.")
        if tool_name.startswith("mcp__") and not tool_name.startswith("mcp__companion__"):
            hint = ("On the owner's servers only the tools reviewed as reads run freely. Any "
                    "other tool there (it writes, sends or spends, or nobody has reviewed "
                    "it yet) runs after his tap: ask with ask_to_use_tool (server, tool, "
                    "the exact input). If the server is not attached in this waking, the "
                    "tool is not there.")
        return PermissionResultDeny(
            message=f"'{tool_name}' is not allowed in this waking. {hint}")


def describe(row: sqlite3.Row) -> str:
    """A proposal in a few plain words, for cards, lists and replies."""
    try:
        spec = json.loads(row["spec"])
    except ValueError:
        spec = {}
    kind = row["action_kind"]
    if kind == "code_change":
        return f"code change: {str(spec.get('title', ''))[:90]}"
    if kind == "activate_skill":
        return f"turn on the skill '{spec.get('name', '')}'"
    if kind == "keep_skill":
        return f"keep the skill '{spec.get('name', '')}' on after its trial"
    if kind == "update_policy":
        return "update of my POLICY rules"
    if kind == "send_x_post":
        return f"X post: \"{str(spec.get('text', ''))[:70]}\""
    if kind == "revert_self_change":
        return f"undo my change {str(spec.get('sha', ''))[:8]}"
    if kind == "use_tool":
        # The start of the input, in plain words, so two calls of one tool read apart in
        # a list. One line: an input's own line breaks never reach a list.
        arguments = spec.get("arguments") if isinstance(spec.get("arguments"), dict) else {}
        given = " ".join(", ".join(
            f"{k}: {v if isinstance(v, str) else json.dumps(v, ensure_ascii=False)}"
            for k, v in arguments.items()).split())
        return (f"use the tool '{str(spec.get('tool', ''))[:60]}' on "
                f"'{str(spec.get('server', ''))[:40]}'"
                + (f" ({given[:70]}{'…' if len(given) > 70 else ''})" if given else ""))
    return kind.replace("_", " ")


def numbered(rows: list[sqlite3.Row]) -> str:
    """Waiting proposals as a numbered list; choice_buttons carries the same numbers."""
    return "\n".join(f"{n}. {describe(r)}" for n, r in enumerate(rows, 1))


def choice_buttons(row: sqlite3.Row) -> Buttons:
    """Approve / Deny for one proposal. Only ever sent under that proposal's own card."""
    return [[("✅ Approve", f"apr:{row['id']}:y"), ("❌ Deny", f"apr:{row['id']}:n")]]


def list_row(row: sqlite3.Row, number: int | None = None) -> list[tuple[str, str]]:
    """One proposal's buttons in a list: Approve / Deny, or Show / Deny for a kind that is
    approved on its card only."""
    n = f" {number}" if number else ""
    first = ((f"🔎 Show{n}", f"apr:{row['id']}:s") if row["action_kind"] in CARD_ONLY_KINDS
             else (f"✅ Approve{n}", f"apr:{row['id']}:y"))
    return [first, (f"❌ Deny{n}", f"apr:{row['id']}:n")]


def _days(seconds: float) -> str:
    days = round(seconds / 86400)
    return f"{days} days" if days >= 2 else f"{max(1, round(seconds / 3600))} hours"


@dataclass(frozen=True)
class Intent:
    """What one of the owner's messages says about pending proposals."""
    verdict: str                 # approve | deny
    explicit: bool               # he used an approval or denial word, not only yes / ok / no
    ids: tuple[str, ...]         # proposals he named by id
    everything: bool             # "all", "both", "hepsi"
    kinds: frozenset[str]        # "the skill", "the post": narrows which proposal he means
    rest: str                    # what follows the decision: his reason, or a message for Fred
    doubtful: bool               # a "not" / "don't", or the rest talks about proposals again


_TOKEN = re.compile(r"[0-9a-zçğıöşü']+")
_APPROVE_WORDS = frozenset(
    "approve approved approving confirm confirmed confirming "
    "onayla onaylıyorum onayladım onay kabul".split())
# Not "cancel" or "decline": "cancel my alarm" is not about a proposal.
_DENY_WORDS = frozenset("deny denied reject rejected refuse refused reddet reddediyorum".split())
_YES_WORDS = frozenset("yes yep yeah yup ok okay okey sure evet tamam olur".split())
_NO_WORDS = frozenset("no nope hayır hayir".split())
_ALL_WORDS = frozenset("all both everything hepsi hepsini".split())
_NEGATIONS = frozenset("not dont don't never cannot can't wont won't".split())
_FILLER = frozenset(
    "i i'm im we is are it this that the a them these those one ones and do go ahead fred "
    "change changes fix fixes proposal proposals proposed request requests bunu".split())
_POLITE = frozenset("please pls lütfen thanks thank teşekkürler sağol".split())
# Words that end the decision and start something else ("approve, but also check X").
_BOUNDARY = frozenset("however but then also because since though although so as for "
                      "ama fakat ancak çünkü".split())
_KIND_WORDS = {"skill": "activate_skill", "skills": "activate_skill",
               "code": "code_change", "patch": "code_change", "merge": "code_change",
               "policy": "update_policy", "post": "send_x_post", "posts": "send_x_post",
               "tweet": "send_x_post", "tweets": "send_x_post"}
_PUNCT = re.compile(r"[.,;:!\n-]")


def read_intent(text: str, known_ids: Collection[str]) -> Intent | None:
    """Read a decision about proposals out of a chat message; None when it is not one.

    The message must START with the decision, in words this gate knows: "approve", "I
    confirm and approve", "Confirm 8db9c12f", "I approve all", "reject the post". What
    follows counts as `rest` only after punctuation, a politeness word, or a word like
    "but" / "because" ("deny, it breaks X"; "approve. Also look at Y"); with a named id a
    denial may run straight into its reason ("DENY 8db9c12f too risky"). Any other
    continuation means the sentence is about something else ("confirm you got my file",
    "reject that paper's claim", "no problem") and the answer is None, as it is for every
    question. A bare yes / ok / no is a decision only as the whole message.

    Pure text logic. Whether anything happens is decided by Broker.maybe_handle_text.
    """
    raw = text.strip()
    if not raw or "?" in raw:
        return None
    verdicts: set[str] = set()
    yes = no = negated = everything = False
    ids: list[str] = []
    kinds: set[str] = set()
    end = len(raw)
    decided_at: int | None = None    # end of the last approval / denial / yes / no word
    anchor = 0                       # end of the last word that belongs to the decision
    polite_at: int | None = None     # a "please" / "thanks" after the decision: a break
    for m in _TOKEN.finditer(raw.lower()):
        word = m.group().strip("'")
        if word in known_ids:
            ids.append(word)
        elif word in _APPROVE_WORDS:
            verdicts.add("approve")
            decided_at = m.end()
        elif word in _DENY_WORDS:
            verdicts.add("deny")
            decided_at = m.end()
        elif word in _YES_WORDS:
            yes, decided_at = True, m.end()
        elif word in _NO_WORDS:
            no, decided_at = True, m.end()
        elif word in _ALL_WORDS:
            everything = True
        elif word in _NEGATIONS:
            negated = True
        elif word in _KIND_WORDS:
            kinds.add(_KIND_WORDS[word])
        elif word in _FILLER:
            continue
        elif word in _POLITE:
            if decided_at is not None and polite_at is None:
                polite_at = m.start()
            continue
        elif decided_at is None:
            return None                       # ordinary talk before any decision word
        else:                                 # the first word that is not part of the decision
            sep = _PUNCT.search(raw, anchor, m.start())
            if sep is not None:
                end = sep.start()
            elif polite_at is not None:
                end = polite_at
            elif word in _BOUNDARY:
                end = m.start()
            elif ids and verdicts == {"deny"}:
                end = anchor                  # "DENY <id> too risky for now"
            else:
                return None                   # "confirm you got my file", "no problem"
            break
        anchor = m.end()
    if verdicts == {"approve", "deny"} or (yes and no):
        return None
    explicit = bool(verdicts)
    verdict = next(iter(verdicts), "") or ("approve" if yes else "deny" if no else "")
    if not verdict:
        return None
    rest = raw[end:].strip(" \t\r\n.,;:!-")
    rest_words = {m.group().strip("'") for m in _TOKEN.finditer(rest.lower())}
    if rest_words <= _POLITE | _FILLER | {"you"}:
        rest = ""                             # "approve, thanks": nothing more was said
    if not explicit and (rest or negated or ids or kinds or everything):
        return None                           # "ok, I'll look tomorrow", "not ok": conversation
    # "Approve. No.", "deny yes", "approve, but not the post": he said two things.
    doubtful = (negated or (verdict == "approve" and no) or (verdict == "deny" and yes)
                or bool(rest_words & (_APPROVE_WORDS | _DENY_WORDS | _YES_WORDS | _NO_WORDS
                                      | set(_KIND_WORDS) | set(known_ids) | _NEGATIONS)))
    return Intent(verdict, explicit, tuple(dict.fromkeys(ids)), everything, frozenset(kinds),
                  rest, doubtful)


@dataclass
class TextOutcome:
    """What the gate did with one of the owner's messages."""
    reply: str                                        # what the gate tells him
    buttons: Buttons | None = None                    # set when he is asked to tap
    rest: str = ""                                    # what he wrote besides the decision, for Fred
    approved: list[str] = field(default_factory=list)  # plain names of what was approved
    acted: bool = False                               # a proposal was approved or denied


class Broker:
    """Persisted Class B approval flow (typed action specs)."""

    def __init__(self, conn: sqlite3.Connection, send_card: SendCard,
                 executors: dict[str, Executor],
                 enrichers: dict[str, Enricher] | None = None,
                 on_denied: OnDenied | None = None,
                 undoers: dict[str, Executor] | None = None,
                 reviewer: Reviewer | None = None) -> None:
        self.conn = conn
        self.send_card = send_card
        self.executors = executors
        self.enrichers = enrichers or {}
        self.on_denied = on_denied   # runtime: tell Fred why, drop a refused code branch
        self.undoers = undoers or {}   # how to take back a kind that went on without asking
        self.reviewer = reviewer       # the second reader; None = no advice on cards
        self._apply_lock = asyncio.Lock()   # one proposal at a time (see propose)
        self._running = 0            # executors in progress (a merge takes minutes)
        self._lists: dict[str, list[str]] = {}   # "Approve all" button -> the ids it listed

    @property
    def busy(self) -> bool:
        """True while an approved action is being carried out."""
        return self._running > 0

    def buttons(self, rows: list[sqlite3.Row]) -> Buttons:
        """Approve / Deny for one proposal; one numbered row each, plus 'all', for several.

        Numbers, because two versions of one change start with the same words and a phone
        button shows about 30 characters: the text above says what each number is. "Approve
        all" covers exactly the rows of this list that are not public posts: the ids are kept
        here under a short key (a tap after a restart finds no key and asks for a new list).
        """
        if len(rows) == 1:
            return [list_row(rows[0])]
        out: Buttons = [list_row(r, n) for n, r in enumerate(rows, 1)]
        listed = [r["id"] for r in rows if r["action_kind"] not in IRREVERSIBLE_KINDS]
        if len(listed) > 1:
            key = uuid.uuid4().hex[:8]
            self._lists[key] = listed
            for old in list(self._lists)[:-20]:
                del self._lists[old]
            out.append([("✅ Approve all", f"apr:all:{key}")])
        return out

    # ------------------------------------------------------------------ propose
    async def propose(self, kind: str, payload: dict[str, Any], evidence: str) -> str:
        """Persist a Class B action spec and send the approval card (or, for a kind that
        needs no approval when nothing holds it back, carry it out). Returns status text."""
        # One at a time, whatever the kind: the limits checked at the start (so many waiting
        # per kind, so many second readings a day, what an enricher counted) must still be
        # true when the row is written, and the second reader is asked in between, which
        # takes up to minutes. Four apply-now proposals at once all passed a limit of two in
        # the audit of 2026-11-22; in the load test of 2026-11-29 twenty overlapping
        # proposals of an ordinary kind all passed the limit of two waiting, and each asked
        # for a reading.
        async with self._apply_lock:
            return await self._propose(kind, payload, evidence)

    async def _propose(self, kind: str, payload: dict[str, Any], evidence: str) -> str:
        if kind not in self.executors:
            return f"refused: unknown change kind '{kind}' (known: {sorted(self.executors)})"
        if not isinstance(payload, dict):
            # '[]' is valid JSON: it used to be stored, shown on a card, and to crash the
            # executor at the moment the owner tapped Approve.
            return "refused: the payload must be a JSON object, e.g. {\"name\": \"...\"}"
        # Back-pressure: unapproved proposals of one kind must not pile up unread. The owner
        # once had seven X-post approvals queued because Fred could not see its own backlog.
        waiting = self.conn.execute(
            "SELECT COUNT(*) c FROM approvals WHERE status='pending' AND action_kind=?",
            (kind,)).fetchone()["c"]
        if waiting >= MAX_PENDING_PER_KIND:
            LOG.info("proposal refused: %d '%s' already pending", waiting, kind)
            return (f"refused: you already have {waiting} '{kind}' proposals waiting on the owner. "
                    "Wait for him to answer those, or withdraw one you no longer want "
                    "(withdraw_proposal), before proposing another.")
        extra_card = ""
        if kind in self.enrichers:
            try:
                extra_card, payload = self.enrichers[kind](payload)
            except Exception as e:  # noqa: BLE001 - a bad proposal must not crash the waking
                return f"refused: could not prepare '{kind}': {e}"
        review = await self._second_opinion(kind, payload, evidence)
        # Does it go on without asking? Only a listed kind, only when nothing holds it back.
        hold = ""
        apply_now = False
        if kind in APPLY_NOW_KINDS:
            hold = " ".join(str(payload.get("hold") or "").split())
            if kind not in self.enrichers:   # then "hold" would be whatever Fred wrote
                hold = "its checks are not installed"
            elif not hold and kind not in self.undoers:
                hold = "it could not be undone"
            elif not hold and review is None:
                hold = "the second reader could not be asked"
            elif not hold and review["verdict"] != "allow":
                hold = "the second reader did not clear it"
            elif not hold and not review["tested"]:
                hold = "the second reader has not passed its test in its current form"
            apply_now = not hold
            payload = {**payload, "applied_without_asking": apply_now}
        approval_id = uuid.uuid4().hex[:8]
        ttl = TTL_BY_KIND.get(kind, APPROVAL_TTL_SECONDS)
        with self.conn:
            self.conn.execute(
                "INSERT INTO approvals(id, ts, action_kind, spec, evidence, status, ttl_seconds, "
                "review) VALUES (?,?,?,?,?, 'pending', ?, ?)",
                (approval_id, time.time(), kind, json.dumps(payload, ensure_ascii=False),
                 evidence[:1500], ttl, json.dumps(review) if review else ""))
        # The card is read on a phone: what it is, why, and how to answer. No JSON, no diff.
        row = self._fetch(approval_id)
        why = " ".join(evidence.split())
        body = extra_card.strip() or ("Details: " + json.dumps(payload, ensure_ascii=False)[:300])
        advice = ("" if review is None else
                  "\n\n🔎 Second opinion (advice only, from a separate model that read just "
                  f"this proposal): {ADVICE[review['verdict']]}. {review['reason']}")
        if apply_now:
            return await self._apply_now(row, body, advice)
        card = self._card(row, body, why, advice, hold)
        try:
            sent = await self.send_card(card, choice_buttons(row), approval_id)
        except Exception:  # noqa: BLE001 - not sent is not sent, whatever the cause
            LOG.exception("approval card for %s could not be sent", approval_id)
            sent = False
        LOG.info("Class B proposed: %s kind=%s (card sent: %s)", approval_id, kind, bool(sent))
        if not sent:
            # The proposal is kept (it is listed for the owner with every morning brief), but
            # Fred must not be told it is in front of him. Until 2026-12-02 the answer
            # here was "approval requested" whether or not anything had reached the owner.
            LOG.warning("approval card for %s could not be sent (unbound?)", approval_id)
            return (f"NOT delivered (id {approval_id}): the proposal is recorded, but its "
                    "card could not be sent to the owner right now. He will see it in the list "
                    "that comes with his next morning brief. Do not tell him it is on his "
                    "phone, and do not propose it again: it holds one of your "
                    f"{MAX_PENDING_PER_KIND} places for this kind until he decides or you "
                    "withdraw it (withdraw_proposal).")
        return (f"approval requested (id {approval_id}); it will execute if the owner approves "
                f"(valid {ttl // 3600}h)")

    @staticmethod
    def _card(row: sqlite3.Row, body: str, why: str, advice: str, hold: str) -> str:
        """The card of one proposal. Everything between the first and the last line is
        Fred's own wording and may be wrong or (if Fred was misled by something it read)
        misleading. The first and last lines are this gate's, and so is the text on any
        button list sent later."""
        kind = row["action_kind"]
        how = ("Tap a button (this kind is approved by a tap only)."
               if kind in IRREVERSIBLE_KINDS else
               "Tap a button, or reply to this card with just approve or deny.")
        left = max(0, row["ts"] + row["ttl_seconds"] - time.time())
        return (f"🔐 Fred asks: {describe(row)}\n\n{body}"
                + (f"\n\nFred's reason: {why[:EVIDENCE_ON_CARD_CHARS]}" if why and kind not in
                   CARD_HAS_OWN_WHY else "")
                + advice
                + (f"\n\nWhy this one needs your tap: {hold[:400]}." if hold else "")
                + f"\n\n{CARD_CONSEQUENCE.get(kind, '')} {how}".rstrip()
                + f" It waits {_days(left)}. [{row['id']}]")

    async def show(self, approval_id: str) -> str:
        """Send a waiting proposal's card again, with its own buttons (the 'Show' button of
        a list). The body is the one frozen when Fred asked. Returns what to tell the owner."""
        row, problem = self._open(approval_id)
        if row is None:
            return problem
        try:
            spec = json.loads(row["spec"])
            review = json.loads(row["review"]) if row["review"] else None
        except ValueError:
            spec, review = {}, None
        body = str(spec.get("card") or "").strip()
        if not body:
            return f"{describe(row)}: its card cannot be shown again. Deny it; Fred can ask again."
        advice = ("" if not isinstance(review, dict) or review.get("verdict") not in ADVICE else
                  "\n\n🔎 Second opinion (advice only, from a separate model that read just "
                  f"this proposal): {ADVICE[review['verdict']]}. {review.get('reason', '')}")
        card = self._card(row, body, " ".join(str(row["evidence"]).split()), advice, "")
        sent = await self.send_card(card, choice_buttons(row), approval_id)
        return "Its card is below; decide there." if sent else "I could not send the card."

    async def _second_opinion(self, kind: str, payload: dict[str, Any],
                              evidence: str) -> dict[str, Any] | None:
        """Ask the second reader. None when there is none, it failed, or today's readings
        are used up. Whatever it returns is cut down to a known shape here."""
        if self.reviewer is None:
            return None
        asked = self.conn.execute("SELECT COUNT(*) c FROM approvals WHERE ts > ? AND review != ''",
                                  (time.time() - 86400,)).fetchone()["c"]
        if asked >= MAX_REVIEWS_PER_DAY:
            LOG.info("no second reading: %d already in the last 24 hours", asked)
            return None
        try:
            review = await self.reviewer(kind, payload, evidence)
        except Exception:  # noqa: BLE001 - advice failing must never fail the proposal
            LOG.exception("second reader failed")
            return None
        if not isinstance(review, dict) or review.get("verdict") not in ADVICE:
            return None
        reason = " ".join(str(review.get("reason") or "").split())[:ADVICE_CHARS]
        return {"verdict": review["verdict"], "reason": reason or "no reason given",
                "tested": review.get("tested") is True, "model": str(review.get("model", ""))}

    async def _apply_now(self, row: sqlite3.Row, body: str, advice: str) -> str:
        """Carry out a proposal that needs no approval, tell the owner in one message, and leave
        him an Undo button. Returns the text for Fred.

        The rule this keeps: nothing stays on that the owner was not told about. The row is
        marked applied only after his message went out. If the message cannot be sent, the
        action is taken back. If the process stops in between, the row is still 'approved',
        and the runtime takes the action back at boot (fail_interrupted).
        """
        approval_id, kind = row["id"], row["action_kind"]
        spec = json.loads(row["spec"])
        with self.conn:
            self.conn.execute("UPDATE approvals SET status='approved', resolved_ts=? "
                              "WHERE id=? AND status='pending'", (time.time(), approval_id))
        LOG.info("Class B applied without asking: %s kind=%s", approval_id, kind)
        self._running += 1
        try:
            try:
                outcome = await self.executors[kind](spec)
            except Exception as e:  # noqa: BLE001 - reported to Fred; the executor undid itself
                LOG.exception("executor failed for %s", approval_id)
                self._set_status(approval_id, "failed")
                return f"refused: it could not be carried out: {str(e) or type(e).__name__}"
            # First and last lines are this gate's; the middle is Fred's text and the reader's.
            note = (APPLIED_NOTE.get(kind, "Fred did this without asking: " + describe(row))
                    .replace("{name}", str(spec.get("name", ""))[:60])
                    + f"\n\n{body.split(chr(10) + chr(10))[0][:300]}{advice}"
                    + f"\n\nNothing is needed from you. Tap Undo to take it back. [{approval_id}]")
            try:
                sent = await self.send_card(note, [[("↩️ Undo", f"apr:{approval_id}:u")]],
                                            approval_id)
            except Exception:  # noqa: BLE001 - not told is not told, whatever the cause
                LOG.exception("note for %s could not be sent", approval_id)
                sent = False
            if not sent:
                try:
                    await self.undoers[kind]({**spec, "undo_reason": "the owner could not be told"})
                except Exception:  # noqa: BLE001
                    LOG.exception("could not take %s back after its note failed", approval_id)
                    self._set_status(approval_id, "applied")   # it IS on: keep that visible
                    return ("it went on, but the owner could not be told and it could not be taken "
                            "back. Tell him yourself in your next message to him.")
                self._set_status(approval_id, "failed")
                return ("refused: the owner cannot be reached right now, and nothing goes on "
                        "without him being told. It is off again; propose it again later.")
            self._set_status(approval_id, "applied")
        finally:
            self._running -= 1
        return (f"done without asking (id {approval_id}): {outcome} the owner was told and can "
                "undo it with one tap.")

    async def undo(self, approval_id: str) -> str:
        """The owner's Undo on something that went on without asking. Returns what to tell him."""
        row = self._fetch(approval_id)
        if row is None:
            return f"I have no record with the id {approval_id}."
        undoer = self.undoers.get(row["action_kind"])
        claimed = 0
        if undoer is not None:
            with self.conn:
                claimed = self.conn.execute(
                    "UPDATE approvals SET status='undone', resolved_ts=? WHERE id=? AND "
                    "status='applied'", (time.time(), approval_id)).rowcount
        if claimed != 1:
            return f"{describe(row)}: nothing to undo (it is {row['status']})."
        LOG.info("Class B undone by the owner: %s kind=%s", approval_id, row["action_kind"])
        try:
            outcome = await undoer(json.loads(row["spec"]))
        except Exception as e:  # noqa: BLE001 - reported; the button's row is open again
            LOG.exception("undo failed for %s", approval_id)
            self._set_status(approval_id, "applied")
            return (f"⚠️ Undo did not go through: {describe(row)}.\n"
                    f"{str(e) or type(e).__name__}")
        await self._tell_denied(row, UNDONE_BY_OWNER)
        return f"↩️ Undone. {outcome}"

    # ------------------------------------------------------------------ resolve
    def _fetch(self, approval_id: str) -> sqlite3.Row | None:
        return self.conn.execute("SELECT * FROM approvals WHERE id=?", (approval_id,)).fetchone()

    def _open(self, approval_id: str) -> tuple[sqlite3.Row | None, str]:
        """(proposal still open for a decision, or None plus what to tell the owner)."""
        row = self._fetch(approval_id)
        if row is None:
            return None, f"I have no proposal with the id {approval_id}."
        if row["status"] == "pending" and time.time() - row["ts"] > row["ttl_seconds"]:
            self._set_status(approval_id, "expired")
            return None, f"{describe(row)}: that one expired; Fred has to propose it again."
        if row["status"] == "applied":
            return None, (f"{describe(row)}: it already went on without asking. Tap Undo on "
                          "its message to take it back.")
        if row["status"] != "pending":
            return None, f"{describe(row)}: already {row['status']}."
        return row, ""

    async def approve(self, approval_id: str) -> str:
        """Approve one proposal and run it. Returns what to tell the owner."""
        row, problem = self._open(approval_id)
        return problem if row is None else await self._approve_and_execute(row)

    async def deny(self, approval_id: str, reason: str = "") -> str:
        """Refuse one proposal; the reason (if any) reaches Fred."""
        row, problem = self._open(approval_id)
        if row is None:
            return problem
        self._set_status(approval_id, "denied")
        LOG.info("Class B denied: %s", approval_id)
        await self._tell_denied(row, reason)
        return f"❌ Denied: {describe(row)}." + (" Fred gets your reason." if reason else "")

    async def withdraw(self, approval_id: str, reason: str = "") -> str:
        """Fred takes back its own pending proposal (always safe: nothing runs)."""
        row, problem = self._open(approval_id)
        if row is None:
            return f"refused: {problem}"
        self._set_status(approval_id, "withdrawn")
        LOG.info("Class B withdrawn by Fred: %s", approval_id)
        await self._tell_denied(row, f"withdrawn by Fred: {reason}" if reason else "withdrawn by Fred")
        return f"withdrawn: {describe(row)} [{approval_id}]. The owner's card for it no longer works."

    async def _tell_denied(self, row: sqlite3.Row, reason: str) -> None:
        if self.on_denied is None:
            return
        try:
            await self.on_denied(row, reason)
        except Exception:  # noqa: BLE001 - bookkeeping must not undo the design decision
            LOG.exception("on_denied hook failed for %s", row["id"])

    async def handle_callback(self, data: str) -> str | None:
        """Handle button taps: 'apr:<id>:y|n', 'apr:<id>:u' (undo something that went on
        without asking), and 'apr:all:<key>' for the proposals that one list showed.
        Returns outcome text."""
        if not data.startswith("apr:"):
            return None
        try:
            _, approval_id, verdict = data.split(":", 2)
        except ValueError:
            return None
        if approval_id == "all":
            listed = self._lists.pop(verdict, None)
            if listed is None:
                return "That button is out of date. Write approve to get a fresh list."
            return "\n".join([await self.approve(i) for i in listed])
        if verdict == "u":
            return await self.undo(approval_id)
        if verdict == "s":
            return await self.show(approval_id)
        if verdict != "y":
            return await self.deny(approval_id)
        return await self.approve(approval_id)

    async def maybe_handle_text(self, text: str,
                                reply_card: str | None = None) -> TextOutcome | None:
        """The owner's own words about a proposal. None means: ordinary conversation, for Fred.

        reply_card: id of the proposal whose card this message is a Telegram reply to, else
        None. Being the newest message is not enough: Fred decides when cards appear, so
        only the owner's own act of replying to a card ties his words to it.

        Words act in exactly one situation: the message replies to the card, the whole
        message is the decision, nothing in it is doubtful, and the proposal is not a public
        post. In every other case that reads as a decision he gets the buttons, described by
        this gate, and nothing runs. See the module header for why.
        """
        known = {r["id"] for r in self.conn.execute("SELECT id FROM approvals")}
        intent = read_intent(text, known)
        if intent is None:
            return None
        self.expire_stale()
        pending = self.pending()
        by_id = {r["id"]: r for r in pending}
        gone = [self._open(i)[1] for i in intent.ids if i not in by_id]   # named, not waiting
        if (intent.explicit and reply_card and reply_card not in by_id
                and reply_card not in intent.ids):
            gone.insert(0, self._open(reply_card)[1])     # he replied to a card already decided
        if not pending:
            return TextOutcome("\n".join(gone)) if gone else None
        target = by_id.get(reply_card or "")
        if not intent.explicit:
            # A bare ok / yes / no never decides. In reply to a card it was meant for it,
            # so he gets that card's buttons again.
            if target is None:
                return None
            return TextOutcome(f"To decide on this, please tap:\n{describe(target)}",
                               [list_row(target)])
        named = [by_id[i] for i in intent.ids if i in by_id]
        candidates = named or [r for r in pending if r["action_kind"] in intent.kinds] or pending
        direct = (target is not None and not intent.doubtful and not intent.everything
                  and not gone and any(r["id"] == target["id"] for r in candidates))
        if direct and intent.verdict == "deny":
            return TextOutcome(await self.deny(target["id"], intent.rest), acted=True)
        if (direct and intent.verdict == "approve" and not intent.rest
                and target["action_kind"] not in IRREVERSIBLE_KINDS):
            name = describe(target)
            return TextOutcome(await self.approve(target["id"]), approved=[name], acted=True)
        if target is not None and not (intent.everything or intent.doubtful or named):
            shown = [target]                  # he replied to this card: show this one
        else:
            shown = pending if (intent.everything or intent.doubtful) else candidates
        if len(shown) == 1:
            ask = f"Waiting for your decision, please tap:\n{describe(shown[0])}"
        else:
            ask = f"{len(shown)} proposals are waiting. Tap the one you mean:\n{numbered(shown)}"
        return TextOutcome("\n".join([*gone, ask]), self.buttons(shown), rest=intent.rest)

    async def _approve_and_execute(self, row: sqlite3.Row) -> str:
        approval_id = row["id"]
        # Atomic claim: only the first caller flips pending->approved. A double-tapped button
        # or a button+typed race (now possible under concurrent_updates) loses here and cannot
        # double-execute — the executor runs exactly once.
        with self.conn:
            cur = self.conn.execute(
                "UPDATE approvals SET status='approved', resolved_ts=? WHERE id=? AND status='pending'",
                (time.time(), approval_id))
        if cur.rowcount != 1:
            return f"{describe(row)}: already decided."
        LOG.info("Class B approved: %s kind=%s", approval_id, row["action_kind"])
        self._running += 1
        try:
            payload = json.loads(row["spec"])
            outcome = await self.executors[row["action_kind"]](payload)
            self._set_status(approval_id, "executed")
            return f"✅ Approved and done: {describe(row)}.\n{outcome}"
        except Exception as e:  # noqa: BLE001 - execution failure must be reported, not raised
            LOG.exception("executor failed for %s", approval_id)
            self._set_status(approval_id, "failed")
            return (f"⚠️ Approved, but it did not go through: {describe(row)}.\n"
                    f"{str(e) or type(e).__name__}")
        finally:
            self._running -= 1

    def _set_status(self, approval_id: str, status: str) -> None:
        with self.conn:
            self.conn.execute("UPDATE approvals SET status=?, resolved_ts=? WHERE id=?",
                              (status, time.time(), approval_id))

    def expire_stale(self) -> int:
        """Mark pending approvals past TTL as expired (scheduler job)."""
        with self.conn:
            cur = self.conn.execute(
                "UPDATE approvals SET status='expired', resolved_ts=? "
                "WHERE status='pending' AND ts + ttl_seconds < ?", (time.time(), time.time()))
        if cur.rowcount:
            LOG.info("expired %d stale approvals", cur.rowcount)
        return cur.rowcount

    def fail_interrupted(self) -> list[sqlite3.Row]:
        """At boot: an approval that was claimed but never finished (the process stopped
        while its action ran) is marked failed, so it does not sit in limbo. Returns the
        ones from the last day, which Fred should be told about."""
        rows = self.conn.execute("SELECT * FROM approvals WHERE status='approved' AND "
                                 "resolved_ts > ?", (time.time() - 86400,)).fetchall()
        with self.conn:
            self.conn.execute("UPDATE approvals SET status='failed' WHERE status='approved'")
        return rows

    def pending(self) -> list[sqlite3.Row]:
        return self.conn.execute(
            "SELECT * FROM approvals WHERE status='pending' ORDER BY ts").fetchall()

    def reminder(self) -> tuple[str, Buttons] | None:
        """One message listing everything that waits for the owner, with its buttons; None when
        nothing does. Sent with the morning brief, so a proposal is never just a card that
        scrolled away overnight."""
        self.expire_stale()
        rows = self.pending()
        if not rows:
            return None
        now = time.time()
        lines = [f"{n}. {describe(r)} (waits {_days(max(0, r['ts'] + r['ttl_seconds'] - now))} more)"
                 for n, r in enumerate(rows, 1)]
        return ("🔐 Waiting for your decision:\n" + "\n".join(lines)
                + "\n\nTap to decide."), self.buttons(rows)
