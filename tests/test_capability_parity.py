"""Capability parity: what Fred can reach in CHAT vs when acting alone.

Why this file exists: book-reader access was once added to autonomous wakings but not to
chat, so "read that book for me" failed in conversation while working when Fred acted
alone — and the isolated harness that "verified" it never touched the chat path. These
tests assert the real wiring: both paths route through the same capability registry, and
both hand the gate a read-only server set.
"""
from __future__ import annotations

import ast
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from agent.core import capabilities
from agent.core.companion_tools import CHAT_TOOL_NAMES, PC_TOOL_NAMES
from agent.senses.research import BOOK_TOOL_NAMES

ROOT = Path(__file__).resolve().parents[1]
RUNTIME_SRC = (ROOT / "agent" / "runtime.py").read_text(encoding="utf-8")
ATTENTION_SRC = (ROOT / "agent" / "core" / "attention.py").read_text(encoding="utf-8")


# The chat side of the parity is RUN in tests/test_chat_handler.py since 2026-12-02 (what
# is attached is what the gate knows; a server Fred asks for is attached; the allowlist
# holds every group). The handler left runtime.py for agent/core/chat.py so that a test
# could call it: reading its text had stayed green through three faults in the wiring.
def test_chat_keeps_core_memory_and_pc_tools():
    from agent.core.chat import CHAT_ALLOWLIST
    assert CHAT_TOOL_NAMES <= CHAT_ALLOWLIST and PC_TOOL_NAMES <= CHAT_ALLOWLIST


def test_autonomous_waking_routes_through_capability_registry():
    assert "capabilities.route" in ATTENTION_SRC, "free wakings must route too"


def test_the_free_waking_passes_read_only_servers_to_the_gate():
    """Routing without telling the gate would attach servers whose tools are all denied."""
    assert "read_only_servers" in ATTENTION_SRC, "free-waking gate not told about routed servers"


# --------------------------------------------------- the router can reach what matters
def test_router_can_reach_books_and_web():
    """The capabilities that were once missing from chat must be reachable by intent."""
    assert "book-reader-mcp" in capabilities.route("what books do I have?")
    assert "searxng" in capabilities.route("anything at all")          # core, always on


def test_book_tools_reachable_and_well_formed():
    assert BOOK_TOOL_NAMES
    for name in BOOK_TOOL_NAMES:
        assert name.startswith("mcp__book-reader-mcp__book_"), f"malformed: {name}"


def test_companion_tool_names_are_disjoint_and_prefixed():
    assert not (CHAT_TOOL_NAMES & PC_TOOL_NAMES), "chat/PC tool sets overlap"
    for name in CHAT_TOOL_NAMES | PC_TOOL_NAMES:
        assert name.startswith("mcp__companion__"), f"malformed companion tool name: {name}"


def test_fred_can_discover_and_request_capabilities():
    """Fred must be able to see what exists and ask for it — otherwise routing is a cage."""
    assert "mcp__companion__list_capabilities" in CHAT_TOOL_NAMES
    assert "mcp__companion__request_capability" in CHAT_TOOL_NAMES
