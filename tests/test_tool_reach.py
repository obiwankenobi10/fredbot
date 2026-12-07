"""Every tool within reach, and broken tools are Fred's to get fixed (design decision, 2026-11-28).

The day before, Fred promised to read a 1,048-page book that never converted: the book
reader crashed on it, his three scheduled wakings had no book or file tools, and the tool he
asked for each time was only ever attached to the next chat.
"""
from __future__ import annotations

import subprocess
from pathlib import Path

import pytest

from agent.common.config import CompanionConfig
from agent.core.attention import FREE_TOOLS
from agent.memory import context
from agent.senses import feeds

ROOT = Path(__file__).resolve().parents[1]
RUNTIME = (ROOT / "agent" / "runtime.py").read_text(encoding="utf-8")
BOOK_SERVER = Path(str(Path.home()) + r"\.claude\mcp\book_reader_mcp_server.py")
BOOK_PYTHON = Path(str(Path.home()) + r"\.claude\mcp\venvs\book-reader-mcp\Scripts\python.exe")


def test_a_scheduled_waking_has_a_free_wakings_tools():
    assert 'mcp_servers={"companion": companion_server}, max_turns=8' not in RUNTIME
    assert 'capabilities.route(note, purpose="self-wakeup"' in RUNTIME
    assert "gate=Gate(allowlist=FREE_TOOLS, read_only_servers=frozenset(routed))" in RUNTIME
    assert "max_turns=SELF_WAKING_TURNS" in RUNTIME
    for tool in ("read_file", "write_file", "list_dir"):
        assert f"mcp__companion__{tool}" in FREE_TOOLS
    assert "mcp__book-reader-mcp__book_read_pages" in FREE_TOOLS


def test_a_requested_server_is_attached_in_the_same_conversation():
    # after the chat reply: run in tests/test_chat_handler.py. After a scheduled waking:
    # the runtime calls the same helper.
    assert RUNTIME.count("await chat_handler.continue_with_requested(") == 1


def test_the_request_tool_no_longer_says_next_waking_only():
    src = (ROOT / "agent" / "core" / "companion_tools.py").read_text(encoding="utf-8")
    assert "will be attached to your next waking" not in src
    assert "you get a further turn with it straight after this one" in src


def test_the_prompt_carries_the_tools_rule():
    rule = context.tools_rule()
    for needle in ("request_capability", "queue_source", "stage_code_change",
                   "draft_skill", "new skill", "Never promise work for a later waking"):
        assert needle in rule, needle
    src = (ROOT / "agent" / "memory" / "context.py").read_text(encoding="utf-8")
    assert "        tools_rule(),\n" in src
    assert "ask him to phrase it as a recall" not in src


BOOKS = {"data": [
    {"title": "Introduction to Probability", "url": "https://open.umn.edu/opentextbooks/textbooks/x",
     "language": "eng", "copyright_year": 2006, "license": "Free Documentation License (GNU)",
     "description": "A textbook on probability and reinforcement learning for a first course.",
     "contributors": [{"first_name": "Charles", "last_name": "Grinstead"}],
     "formats": [{"type": "Online", "url": "https://example.org/read"},
                 {"type": "PDF", "url": "https://example.org/book.pdf"}]},
    {"title": "Inteligencia Artificial", "url": "https://open.umn.edu/opentextbooks/textbooks/y",
     "language": "spa", "description": "LLM", "contributors": [], "formats": []},
    {"title": "", "url": "https://open.umn.edu/opentextbooks/textbooks/z", "language": "eng"},
]}


def test_open_books_enter_the_feed_with_licence_and_full_text(tmp_path):
    from agent.memory import db as db_mod
    from agent.memory.episodic import Journal
    gatherer = feeds.FeedGatherer(CompanionConfig(), Journal(db_mod.connect(tmp_path / "t.sqlite")))
    items = gatherer._book_items(BOOKS)
    assert [i.title for i in items] == ["Introduction to Probability"]
    book = items[0]
    assert book.source == "book" and book.author == "Charles Grinstead"
    assert "licence: Free Documentation License" in book.summary
    assert "Full text: https://example.org/book.pdf" in book.summary
    assert book.score > 0
    assert CompanionConfig().book_feeds_enabled is True


@pytest.mark.machine
@pytest.mark.skipif(not (BOOK_SERVER.is_file() and BOOK_PYTHON.is_file()),
                    reason="the owner's book reader is not on this machine")
def test_the_book_reader_passes_its_own_selftest():
    """Text on every page, a readable book when the layout library fails, and a conversion
    that finishes after the session that started it was killed."""
    run = subprocess.run([str(BOOK_PYTHON), str(BOOK_SERVER), "--selftest"],
                         capture_output=True, text=True, timeout=300, check=False)
    assert run.returncode == 0 and "SELFTEST PASSED" in run.stdout, run.stdout[-600:]
