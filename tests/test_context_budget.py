"""The context budget: capping results before they enter context.

Why this file exists: 97.1% of every token Fred has spent is INPUT (33.8:1 over 96
wakings), and a tool result is re-read on EVERY later turn. Measured 25k-44k tokens per
tool call against a 4.2k system prompt. So the growth term is uncapped external MCP
results, and capping them is worth ~34x what any output-side thrift is worth.
"""
from __future__ import annotations

import asyncio
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pytest

from agent.core import context_budget as cb


@pytest.fixture(autouse=True)
def _reset_stats():
    for k in cb.STATS:
        cb.STATS[k] = 0
    yield


def run(tool_name: str, response):
    hook = cb.make_result_capper()
    return asyncio.run(hook({"tool_name": tool_name, "tool_response": response}, None, None))


def _text_of(out) -> str:
    spec = out["hookSpecificOutput"]
    return spec.get("updatedMCPToolOutput") or spec.get("updatedToolOutput")


# ----------------------------------------------------------------- the basic contract
def test_small_result_is_left_alone():
    assert run("mcp__searxng__searxng_web_search", "a short answer") == {}
    assert cb.STATS["capped"] == 0


def test_oversized_string_is_capped():
    out = run("mcp__paper-search-mcp__read_arxiv_paper", "x" * 90_000)
    text = _text_of(out)
    assert len(text) < 90_000
    assert cb.STATS["capped"] == 1
    assert cb.STATS["chars_saved"] > 80_000


def test_truncation_says_so_and_says_how_to_get_the_rest():
    """A silent truncation invites Fred to fill the gap from imagination."""
    text = _text_of(run("mcp__scientific-papers__fetch_pdf_content", "y" * 50_000))
    assert "truncated" in text.lower()
    assert "do NOT guess" in text
    assert "narrower query" in text or "page range" in text


def test_freds_own_tools_are_skipped():
    """They cap themselves at source; re-checking costs work and would double-truncate."""
    assert run("mcp__companion__read_file", "z" * 90_000) == {}
    assert cb.STATS["calls"] == 0


# ------------------------------------------------------------------- the MCP shapes
def test_mcp_content_block_shape_is_capped():
    payload = {"content": [{"type": "text", "text": "q" * 40_000}]}
    out = _text_of(run("mcp__github__get_file_contents", payload))
    assert isinstance(out, dict)
    assert len(out["content"][0]["text"]) < 40_000
    assert "truncated" in out["content"][0]["text"].lower()


def test_later_blocks_drop_once_the_budget_is_spent():
    payload = {"content": [{"type": "text", "text": "a" * 9_000},
                           {"type": "text", "text": "b" * 9_000}]}
    out = _text_of(run("mcp__x__y", payload))
    joined = "".join(b.get("text", "") for b in out["content"])
    assert "b" * 100 not in joined, "the second block must not survive a spent budget"


def test_non_text_blocks_survive_untouched():
    """Images and structured blocks must pass through, not be mangled into text."""
    payload = {"content": [{"type": "image", "data": "base64..."},
                           {"type": "text", "text": "t" * 40_000}]}
    out = _text_of(run("mcp__x__y", payload))
    assert out["content"][0] == {"type": "image", "data": "base64..."}


def test_unknown_shape_is_never_touched():
    """Truncating a structure we do not understand risks corrupting it into false data."""
    weird = {"rows": [1, 2, 3], "meta": object()}
    assert run("mcp__x__y", weird) == {}


# ------------------------------------------------------------------- plumbing details
def test_mcp_and_builtin_use_different_keys():
    mcp = run("mcp__searxng__searxng_web_search", "m" * 40_000)
    assert "updatedMCPToolOutput" in mcp["hookSpecificOutput"]
    builtin = run("WebFetch", "b" * 40_000)
    assert "updatedToolOutput" in builtin["hookSpecificOutput"]


def test_savings_are_reported_not_claimed():
    assert "no external tool results yet" in cb.session_savings().replace(" seen", "")
    run("mcp__x__y", "c" * 40_000)
    line = cb.session_savings()
    assert "1/1 results capped" in line and "tokens" in line


# ------------------------------------------------- the failure path (measured live)
def run_fail(tool_name: str, error: str):
    hook = cb.make_failure_advisor()
    return asyncio.run(hook({"tool_name": tool_name, "error": error}, None, None))


def test_oversize_failure_gets_a_narrower_retry_hint():
    """Measured live: scientific-papers returned 145,853 chars and ERRORED rather than
    being capped — the failure path fires, not PostToolUse, so it needs its own answer."""
    out = run_fail("mcp__scientific-papers__fetch_pdf_content",
                   "MCP tool response (145853 chars) exceeds maximum allowed tokens")
    advice = out["hookSpecificOutput"]["additionalContext"]
    assert "page range" in advice and "narrower query" in advice
    assert "do NOT guess" in advice.lower() or "not guess" in advice.lower()
    assert cb.STATS["oversize_failures"] == 1


def test_ordinary_failures_are_not_hijacked():
    """A 404 or an auth error must not be answered with 'ask for a smaller slice'."""
    assert run_fail("mcp__x__y", "HTTP 404: not found") == {}
    assert run_fail("mcp__x__y", "authentication failed") == {}
    assert cb.STATS["oversize_failures"] == 0
