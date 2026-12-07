"""Reading sessions: a book, read a section at a time, outside the daily allowance.

Design decision, 2026-11-28: "no budget for reading a book". So a reading session is left out of
the daily energy (drives.compute_energy) and of the count of autonomous wakings, and
needs no proactive slot to run. What keeps that from becoming a way round the allowance
is its reach: the book reader, Fred's notes and files, and nothing else, and nothing in it
costs money (reading_convert). It still yields to the owner's own Claude sessions and to a
pause, runs one at a time and at most every READING_MIN_MINUTES, stops when sessions read
nothing (READING_IDLE_LIMIT), and a message to the owner from it follows the usual limits.

Until 2026-12-02 all of this was written inside runtime.mount_components, where no test
could run it (the tests read its source text instead), and the session that waited lived
in memory only: a restart in the middle of a book ended the reading without a word. The
waiting session is now kept by pending.ReadingPlan; this module is the session itself.
"""
from __future__ import annotations

from collections.abc import Awaitable, Callable
from typing import Any

from agent.common import paths
from agent.common.config import CompanionConfig
from agent.common.logging_setup import get_logger
from agent.core import capabilities, pc_tools, replies, taint
from agent.core.approval import Gate
from agent.core.brain import WakingResult
from agent.core.companion_tools import READING_TOOL_NAMES
from agent.core.drives import READING_PURPOSE, compute_energy
from agent.memory import context
from agent.memory.episodic import Journal

LOG = get_logger("companion.reading", "agent.log")

READING_TURNS = 30        # steps in one session (was 16; Design decision, 2026-11-29: faster)
# Of one book_read_pages answer (about 12 pages). At the usual 8,000 a session spent five
# of its turns fetching 17 pages, and every turn re-reads the whole session.
READING_RESULT_CHARS = 32_000
READING_MIN_MINUTES = 2.0       # between sessions (was 20): pacing, not an allowance
READING_IDLE_LIMIT = 3          # sessions in a row that read no page: something is broken
READING_PAGE_CHARS = 2000       # what book_read_pages must return to count as reading
READING_STALL_SECONDS = 6 * 3600
BOOK_SERVER = "book-reader-mcp"
READ_PAGES = "mcp__book-reader-mcp__book_read_pages"
STALLED = ("three reading sessions in a row read no page, so something is broken. "
           "Find out what (book_info, the conversion log) and tell the owner; reading "
           "sessions start again in a few hours")
READING_PROMPT = (
    "You scheduled this reading session for yourself.\nBook: {book}\nYour note: {note}\n\n"
    "This waking has the book reader (book_list, book_info, book_toc, book_search, "
    "book_read_pages; book_get_page_image shows one page as a picture, for formulas "
    "the text leaves out), your memory, your files and your workspace. Nothing else: "
    "no web, no other servers.\n"
    "If book_info says the book is not converted yet, call book_convert, schedule the "
    "next session for 20 minutes from now and stop: the conversion runs by itself. It "
    "never uses paid page reading; for a scanned book, ask the owner in a conversation "
    "(ask_to_use_tool).\n"
    "Read one chapter or section, not the whole book: 40 to 80 pages, about 12 pages "
    "per book_read_pages call. Then write what you learned to a notes file in your workspace (write_file: "
    "the pages you covered, what you understood, what comes next) and store what must "
    "not be lost with remember.\n"
    "If there is more to read, call schedule_reading for the next session before you "
    "finish. Reading sessions use none of your daily energy.\n"
    "Reply QUIET, unless something you read is worth the owner's attention now: then reply "
    "with that message, short and plain.")


def reading_convert(args: dict[str, Any]) -> dict[str, Any]:
    """In a reading session a conversion never uses the paid page reader: the session
    is outside the allowance, so nothing in it may cost money."""
    return {**args, "force_ocr": False, "ocr_route": "none", "max_ocr_pages": 0}


def reading_notes(args: dict[str, Any]) -> dict[str, Any] | str:
    """Notes from a book go to Fred's workspace, not to the folders the owner's Claude Code
    sessions read as work to do."""
    try:
        target = pc_tools._safe_write_path(str(args.get("path", "")))
    except pc_tools.PcToolError as e:
        return f"refused: {e}"
    work = paths.WORKSPACE_DIR.resolve()
    if target != work and work not in target.parents:
        return ("refused: in a reading session your notes go to your workspace only "
                "(workspace/...)")
    return args


READING_RULES: dict[str, Callable[[dict[str, Any]], dict[str, Any] | str]] = {
    "mcp__book-reader-mcp__book_convert": reading_convert,
    "mcp__companion__write_file": reading_notes,
}


class ReadingSession:
    """Runs one reading session when pending.ReadingPlan says it is due.

    Args:
        brain: Fred's brain (one waking at a time).
        journal: The journal (the waking's prompt is built from it).
        cfg: Settings (free_book_reading).
        scheduler: For quiet hours and the proactive budget of a message to the owner.
        send: Sends one message to the owner.
        companion_server: Fred's own tool server.
        ledger: Records the waking (runtime.ledger).
    """

    def __init__(self, brain: Any, journal: Journal, cfg: CompanionConfig, scheduler: Any,
                 send: Callable[[str], Awaitable[Any]], companion_server: Any,
                 ledger: Callable[[str, WakingResult], None]) -> None:
        self.brain, self.journal, self.cfg = brain, journal, cfg
        self.scheduler, self.send, self.companion_server = scheduler, send, companion_server
        self.ledger = ledger
        self.plan: Any = None          # the ReadingPlan that calls this (set by the runtime)

    def stopped(self, book: str, private: bool = False) -> None:
        """ReadingPlan calls this when three sessions in a row read no page."""
        self.journal.record("reflection", f"Reading stopped itself: {STALLED}. Book: "
                            f"{book[:120]}", provenance="system", tags="reading,failure",
                            private=private)

    async def run(self, book: str, note: str, private: bool = False) -> bool | None:
        """One session. True when a page was read, False when none was, None when the
        session did not run at all."""
        free = self.cfg.free_book_reading
        if not free and not compute_energy(self.journal, self.cfg).can_act():
            self.journal.record("action", f"Reading session skipped (energy): {book[:120]}",
                                provenance="system", tags="reading", private=private)
            return None
        spec = capabilities.load_server_specs().get(BOOK_SERVER)
        if spec is None:
            self.journal.record("reflection", "A reading session could not start: the book "
                                "reader is not installed.", provenance="system",
                                tags="reading,failure")
            return None
        result = await self.brain.waking(
            READING_PROMPT.format(book=book, note=note), purpose=READING_PURPOSE,
            gate=Gate(allowlist=READING_TOOL_NAMES,
                      read_only_servers=frozenset({BOOK_SERVER}), adjust=READING_RULES),
            system_prompt=context.build_system_prompt(
                self.cfg, purpose="a reading session you scheduled", journal=self.journal),
            tools=[], mcp_servers={"companion": self.companion_server, BOOK_SERVER: spec},
            max_turns=READING_TURNS, counted=not free, result_chars=READING_RESULT_CHARS,
            # The note was written in an earlier waking, the book is not Fred's words. And
            # a session scheduled after reading a file from outside the project roots
            # starts with that mark (its note may hold what the file said).
            outside=("a book and my note about it",) + ((taint.PRIVATE,) if private else ()))
        self.ledger(READING_PURPOSE, result)
        # A session that read no page three times running is a fault, not reading. From
        # what came back, not from what was called: a call that failed, or that returned
        # "scanned page" placeholders, is not reading. And from this waking's OWN result.
        read_a_page = bool(result.ok and result.tool_chars.get(READ_PAGES, 0) >= READING_PAGE_CHARS)
        if not read_a_page and self.plan is not None \
                and self.plan.idle + 1 >= self.plan.idle_limit:
            return False                      # the session that stops reading sends nothing
        text = (result.text or "").strip()
        if not (result.ok and text) or replies.is_silent(text, "QUIET"):
            return read_a_page
        if self.scheduler.in_quiet_hours() or not self.scheduler.try_spend_proactive():
            self.journal.record("fact", f"HELD_FOR_MORNING: {text[:600]}",
                                provenance="self-inferred", tags="held,idea",
                                private=taint.held(result))
            return read_a_page
        await self.send(text)
        return read_a_page
