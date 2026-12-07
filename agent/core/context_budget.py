"""Context budget — capping what enters the context, because that is where the money is.

MEASURED, not assumed (96 wakings, 9.5M tokens):
  - 97.1% of every token Fred has ever spent is INPUT. Input:output is 33.8:1.
    Fred barely writes; it reads. So output-side thrift is worth ~3% and is not worth
    doing, while anything that shrinks the context pays 34x.
  - Cost is not "per waking", it is per TURN: every turn re-reads the whole accumulated
    context. Measured 25k-44k tokens per tool call on expensive wakings against a 4.2k
    system prompt, so ~85% of each turn is neither prompt nor identity — it is tool
    results, re-read again and again.
  - A result therefore costs (its size) x (turns remaining), not (its size). A 30k-token
    paper fetched on turn 2 of a 10-turn waking costs 270k tokens, not 30k.
  - Fred's OWN tools were already capped (read_file 20k chars, run_command 8k). The
    uncapped growth came entirely from external MCP servers, which return whatever they
    like: paper-search 34k, scientific-papers 34k, github 38k tokens per call.

So this hook caps results at the boundary, uniformly, for every external server at once —
rather than wrapping each server in a bespoke tool. This is a REDUCTION, not a guard: a
cost cap would refuse work Fred needs, while a smaller result does the same work cheaper.

The truncation notice is deliberately explicit about what was cut and how to get it. A
silent truncation would invite Fred to fill the gap from imagination, which is the exact
failure the bets ledger exists to catch.
"""
from __future__ import annotations

from typing import Any

from agent.common.logging_setup import get_logger

LOG = get_logger("companion.ctxbudget", "agent.log")

# Same cap Fred's own tools already use, so internal and external behave alike.
MAX_RESULT_CHARS = 8_000
OWN_PREFIX = "mcp__companion__"

_NOTE = ("\n\n… [truncated by the context budget: {orig:,} chars kept to {cap:,}. "
         "This result was too big to carry for the rest of this waking, and every later "
         "turn would have re-read all of it. If you need what was cut, call again with a "
         "narrower query, a specific section, or a page range — do NOT guess at the "
         "missing part.]")

# Running totals for the current process, so the saving is measurable rather than claimed.
STATS: dict[str, int] = {"calls": 0, "capped": 0, "chars_in": 0,
                         "chars_saved": 0, "max_chars": 0,
                         "oversize_failures": 0}


def _cap_text(text: str, limit: int = MAX_RESULT_CHARS) -> tuple[str, int]:
    """Return (possibly truncated text, chars saved)."""
    if len(text) <= limit:
        return text, 0
    saved = len(text) - limit
    return text[:limit] + _NOTE.format(orig=len(text), cap=limit), saved


def _cap_payload(payload: Any, limit: int = MAX_RESULT_CHARS) -> tuple[Any, int, int]:
    """Cap a tool result of unknown shape. Returns (new_payload, original_chars, saved).

    Handles the shapes MCP actually returns: a bare string, a {"content": [blocks]} dict,
    or a list of blocks. Anything else is left strictly alone — truncating a structure we
    do not understand risks corrupting it into something that reads as fact.
    """
    if isinstance(payload, str):
        new, saved = _cap_text(payload, limit)
        return new, len(payload), saved

    if isinstance(payload, dict) and isinstance(payload.get("content"), list):
        blocks, orig, saved = _cap_blocks(payload["content"], limit)
        if saved:
            return {**payload, "content": blocks}, orig, saved
        return payload, orig, 0

    if isinstance(payload, list):
        capped, orig, saved = _cap_blocks(payload, limit)
        return (capped if saved else payload), orig, saved

    return payload, 0, 0


def _cap_blocks(items: list[Any], limit: int) -> tuple[list[Any], int, int]:
    """Cap a list whose items are strings or {"type": "text", "text": ...} blocks, with one
    budget for the whole list. Returns (new list, original chars, chars saved).

    Until 2026-12-02 a bare list of text BLOCKS (how searxng and most outside servers
    answer) fell through untouched: such answers entered the context uncapped, whatever
    their size, and were counted as zero characters. Pictures and other blocks pass as
    they are.
    """
    out: list[Any] = []
    orig = saved = 0
    budget = limit
    noted = False
    for item in items:
        text = item if isinstance(item, str) else (
            item.get("text") if isinstance(item, dict) else None)
        if not isinstance(text, str):
            out.append(item)
            continue
        orig += len(text)
        if budget <= 0:                              # later text drops entirely
            saved += len(text)
            continue
        kept = text
        if len(text) > budget:
            saved += len(text) - budget
            kept = text[:budget] + _NOTE.format(orig=orig, cap=limit)
            noted = True
        budget -= min(len(text), budget)
        out.append(kept if isinstance(item, str) else {**item, "text": kept})
    if saved and not noted:
        # The budget ran out exactly at the end of a block: say that more was dropped.
        note = _NOTE.format(orig=orig, cap=limit)
        for index in range(len(out) - 1, -1, -1):
            if isinstance(out[index], str):
                out[index] += note
                break
            if isinstance(out[index], dict) and isinstance(out[index].get("text"), str):
                out[index] = {**out[index], "text": out[index]["text"] + note}
                break
    return out, orig, saved


# Characters each outside tool has returned in the waking that is running (Brain resets it
# when a waking starts). A reading session reads from it whether a page really came back:
# that a call was ALLOWED says nothing, it may have failed or returned placeholders.
WAKING: dict[str, int] = {}


def reset_waking() -> None:
    WAKING.clear()


def measure(payload: Any) -> int:
    """Characters of text in a tool result, in any shape MCP returns: a string, a
    {"content": [blocks]} dict, a list of strings or a list of blocks."""
    if isinstance(payload, str):
        return len(payload)
    if isinstance(payload, dict):
        if isinstance(payload.get("text"), str):
            return len(payload["text"])
        return measure(payload.get("content"))
    if isinstance(payload, list):
        return sum(measure(item) for item in payload)
    return 0


def make_result_capper(limit: int = MAX_RESULT_CHARS):
    """Build the PostToolUse hook that keeps oversized results out of the context.

    limit: characters kept of one result. A reading session passes a larger one: at the
    default a book came in 3 to 4 pages per call (probe of 2026-11-28).
    """
    async def cap_tool_result(input_data: dict[str, Any], tool_use_id: str | None,
                              context: Any) -> dict[str, Any]:
        tool = str(input_data.get("tool_name") or "")
        # Fred's own tools cap themselves at source; re-checking them is wasted work.
        if tool.startswith(OWN_PREFIX):
            return {}
        payload = input_data.get("tool_response")
        new, orig, saved = _cap_payload(payload, limit)
        STATS["calls"] += 1
        STATS["chars_in"] += orig
        WAKING[tool] = WAKING.get(tool, 0) + measure(payload)
        STATS["max_chars"] = max(STATS["max_chars"], orig)
        if not saved:
            # Log the shape when nothing was capped and the payload was not obviously
            # small: that combination means either it really was small, or _cap_payload
            # does not understand this shape and is silently doing nothing.
            if orig == 0:
                LOG.info("context budget: %s returned an unmeasured shape (%s) — "
                         "not capped", tool, type(payload).__name__)
            return {}
        STATS["capped"] += 1
        STATS["chars_saved"] += saved
        LOG.info("context budget: %s returned %s chars -> capped, %s saved (~%s tokens)",
                 tool, f"{orig:,}", f"{saved:,}", f"{saved // 4:,}")
        key = "updatedMCPToolOutput" if tool.startswith("mcp__") else "updatedToolOutput"
        return {"hookSpecificOutput": {"hookEventName": "PostToolUse", key: new}}

    return cap_tool_result


def session_savings() -> str:
    """One line on what the budget actually saved. Claimed numbers are worthless."""
    if not STATS["calls"]:
        return "context budget: no external tool results seen yet"
    return (f"context budget: {STATS['capped']}/{STATS['calls']} results capped, "
            f"{STATS['chars_saved']:,} chars (~{STATS['chars_saved'] // 4:,} tokens) kept "
            f"out of context, before turn-multiplication; biggest result seen "
            f"{STATS['max_chars']:,} chars")


# A tool that dies BECAUSE its result was enormous never reaches the PostToolUse hook —
# the failure path fires instead, and that path cannot rewrite the payload, only add to
# it. Measured live: scientific-papers returned 145,853 chars and errored rather than
# being capped, costing Fred a turn and teaching it nothing. So turn that dead end into
# a cheap, specific retry.
_TOO_BIG_MARKERS = ("too large", "exceeds maximum", "maximum allowed", "token limit",
                    "response too long", "exceeds the limit", "output limit")

_RETRY_ADVICE = (
    "That tool failed because it tried to return far more than fits in your context. "
    "Do NOT retry it unchanged and do NOT guess at the content. Ask for a slice instead: "
    "a page range, a named section, a smaller max_length/limit, or a narrower query. If "
    "the tool offers no way to narrow it, say so plainly rather than working around it "
    "with a guess.")


def make_failure_advisor():
    """Turn an oversized-result failure into an actionable retry instead of a dead turn."""
    async def advise_on_failure(input_data: dict[str, Any], tool_use_id: str | None,
                                context: Any) -> dict[str, Any]:
        err = str(input_data.get("error") or "")
        tool = str(input_data.get("tool_name") or "")
        low = err.lower()
        if not any(m in low for m in _TOO_BIG_MARKERS):
            return {}
        STATS["oversize_failures"] += 1
        LOG.info("context budget: %s failed on size (%s chars of error) — advising a "
                 "narrower retry", tool, f"{len(err):,}")
        return {"hookSpecificOutput": {"hookEventName": "PostToolUseFailure",
                                       "additionalContext": _RETRY_ADVICE}}

    return advise_on_failure
