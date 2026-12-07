"""What code does with a tool's answer before Fred's model sees it (one PostToolUse hook).

Three things, in this order:
1. The mark. If the answer shows a text that carries the private label (taint.PRIVATE_LABEL),
   the waking gets the mark. Audit round 3 (2026-12-02): the label was looked for in
   prompts only, so a waking that read a labelled journal entry through a tool (its own
   database with read_table, a log, a git diff of its workspace) held the text without
   the mark, and the tools that send text out stayed open.
2. The book reader's list of converted books is cut down to the books Fred may read. The
   list gave path, title and author of every document ever converted, 18 of 99 from
   The owner's private folders (same audit).
3. The size cap (context_budget.make_result_capper), on whatever is left.

One hook and not three, because each hook is handed the tool's original answer: a second
hook would not see what the first one took out.
"""
from __future__ import annotations

import json
from collections.abc import Awaitable, Callable
from typing import Any

from agent.common.logging_setup import get_logger
from agent.core import taint

LOG = get_logger("companion.results", "agent.log")

BOOK_LIST = "mcp__book-reader-mcp__book_list"
NOT_CHECKED = ("[The list of converted books could not be checked against the folders you "
               "may read, so it is not shown. Name the book by its path: book_info.]")

Hook = Callable[[dict[str, Any], "str | None", Any], Awaitable[dict[str, Any]]]


def text_of(payload: Any) -> str:
    """All text in a tool answer, in any shape MCP returns: a string, a list of blocks or
    strings, a {"content": [...]} dict, a {"text": ...} block."""
    if isinstance(payload, str):
        return payload
    if isinstance(payload, dict):
        if isinstance(payload.get("text"), str):
            return payload["text"]
        return text_of(payload.get("content"))
    if isinstance(payload, list):
        return "\n".join(text_of(item) for item in payload)
    return ""


def with_text(payload: Any, text: str) -> Any:
    """The same shape as `payload`, holding `text` as its one text block."""
    block = {"type": "text", "text": text}
    if isinstance(payload, dict) and isinstance(payload.get("content"), list):
        return {**payload, "content": [block]}
    if isinstance(payload, list):
        return [block]
    return text


def readable_books(payload: Any) -> Any | None:
    """The book list with only the books Fred may read; None when nothing was taken out."""
    from agent.core import pc_tools
    try:
        data = json.loads(text_of(payload))
        books = data["books"]
        if not isinstance(books, list):
            raise ValueError("no list of books")
    except (ValueError, KeyError, TypeError):
        return with_text(payload, NOT_CHECKED)
    kept = []
    for book in books:
        try:
            pc_tools._read_path(str(book.get("file_path") or ""), content=False)
        except (pc_tools.PcToolError, AttributeError):
            continue
        kept.append(book)
    if len(kept) == len(books):
        return None
    shown = {k: v for k, v in data.items() if k != "cache_dir"}
    shown.update(books=kept, total_cached=len(kept),
                 not_shown=f"{len(books) - len(kept)} converted documents lie in folders "
                           "you may not read")
    return with_text(payload, json.dumps(shown, ensure_ascii=False, indent=1))


def after_tool(capper: Hook) -> Hook:
    """Build the PostToolUse hook: mark, book list, then the size cap `capper`."""
    async def check_tool_result(input_data: dict[str, Any], tool_use_id: str | None,
                                context: Any) -> dict[str, Any]:
        tool = str(input_data.get("tool_name") or "")
        payload = input_data.get("tool_response")
        changed: Any | None = None
        try:
            if taint.PRIVATE_LABEL in text_of(payload) and not taint.private():
                LOG.info("mark set: the answer of %s shows a text written after private "
                         "reading", tool.split("__")[-1])
                taint.note_private()
            if tool == BOOK_LIST:
                changed = readable_books(payload)
        except Exception:  # noqa: BLE001 - a fault here must not show the unchecked answer
            LOG.exception("result check failed for %s", tool)
            changed = with_text(payload, NOT_CHECKED) if tool == BOOK_LIST else None
        if changed is not None:
            input_data = {**input_data, "tool_response": changed}
        out = await capper(input_data, tool_use_id, context)
        if changed is not None and not out:
            key = "updatedMCPToolOutput" if tool.startswith("mcp__") else "updatedToolOutput"
            return {"hookSpecificOutput": {"hookEventName": "PostToolUse", key: changed}}
        return out

    return check_tool_result
