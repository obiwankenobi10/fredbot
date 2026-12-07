"""Capability registry: routing, safety classification, and cost containment."""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pytest

from agent.core import capabilities
from agent.core.approval import Gate


@pytest.mark.machine
def test_registry_reads_real_config():
    names = capabilities.available_server_names()
    assert len(names) > 25, f"expected the owner's full MCP set, got {len(names)}"
    assert "paper-search-mcp" in names
    assert "ccxt-mcp" not in names and capabilities.closed_reason("ccxt-mcp")
    assert capabilities.closed_reason("paper-search-mcp") == ""


def test_trading_server_is_never_reachable():
    """ccxt can place real exchange orders — an unattended agent must not hold it."""
    assert "ccxt-mcp" not in capabilities.available_server_names()
    routed = capabilities.route("buy some crypto on the exchange with ccxt", purpose="chat")
    assert "ccxt-mcp" not in routed


def test_core_servers_always_attached():
    routed = capabilities.route("hello, how are you?", purpose="chat")
    for core in capabilities.CORE_SERVERS:
        assert core in routed, f"{core} should always ride along (it is cheap)"


def test_routing_matches_intent():
    assert "ccxt-mcp" not in capabilities.route("place an order on the exchange",
                                                requested=["ccxt-mcp"]), "closed, even asked for"
    assert "paper-search-mcp" in capabilities.route("find me a recent arxiv paper on agents")
    assert "github" in capabilities.route("look at that github repository")


def test_expensive_server_not_attached_without_intent():
    """GitHub costs 11.5k tokens of schema — it must not ride along on small talk."""
    routed = capabilities.route("how's your day going?", purpose="chat")
    assert "github" not in routed


def test_routing_is_capped():
    """A message hitting many intents must not attach unbounded servers."""
    kitchen_sink = ("solve the integral, prove the theorem, find an arxiv paper, query "
                    "sqlite and duckdb, check github, run a notebook, ask gemini and groq, "
                    "screener tickers, quantum molecular neural fractal time series")
    routed = capabilities.route(kitchen_sink)
    non_core = [n for n in routed if n not in capabilities.CORE_SERVERS]
    assert len(non_core) <= capabilities.MAX_ROUTED_SERVERS


def test_explicit_requests_are_honored():
    routed = capabilities.route("hello", requested=["chroma-mcp", "duckdb-mcp"])
    assert "chroma-mcp" in routed and "duckdb-mcp" in routed


def test_unknown_requested_server_ignored():
    routed = capabilities.route("hello", requested=["not-a-real-server"])
    assert "not-a-real-server" not in routed


# ------------------------------------------------------------------ write safety
@pytest.mark.parametrize("tool", [
    "mcp__sqlite-mcp__write_query", "mcp__sqlite-mcp__create_table",
    "mcp__github__create_pull_request", "mcp__x__send_post",
    "mcp__duckdb-mcp__execute", "mcp__foo__delete_thing", "mcp__foo__update_record",
])
def test_write_tools_classified_unsafe(tool):
    assert not capabilities.is_safe_tool(tool)


@pytest.mark.parametrize("tool", [
    "mcp__sqlite-mcp__read_query", "mcp__sqlite-mcp__list_tables",
    "mcp__paper-search-mcp__search_arxiv", "mcp__duckdb-mcp__list_tables",
    "mcp__github__get_file_contents",
])
def test_read_tools_classified_safe(tool):
    assert capabilities.is_safe_tool(tool)


# ------------------------------------------------------- gate honors the classification
@pytest.mark.asyncio
async def test_gate_allows_reads_on_routed_servers_denies_writes():
    gate = Gate(allowlist=frozenset(), read_only_servers=frozenset({"sqlite-mcp"}))
    allow = await gate.can_use_tool("mcp__sqlite-mcp__read_query", {}, None)
    deny = await gate.can_use_tool("mcp__sqlite-mcp__write_query", {}, None)
    assert type(allow).__name__ == "PermissionResultAllow"
    assert type(deny).__name__ == "PermissionResultDeny"


@pytest.mark.asyncio
async def test_gate_denies_tools_from_unrouted_servers():
    gate = Gate(allowlist=frozenset(), read_only_servers=frozenset({"sqlite-mcp"}))
    deny = await gate.can_use_tool("mcp__some-other__read_thing", {}, None)
    assert type(deny).__name__ == "PermissionResultDeny"


# ------------------------------------------------------- schema cost (measured, not capped)
@pytest.fixture()
def costed(monkeypatch):
    """Known per-turn costs, so budget behaviour is asserted rather than guessed."""
    monkeypatch.setattr(capabilities, "SERVER_TURN_COST",
                        {"paper-search-mcp": 3_365, "scientific-papers": 7_024,
                         "sympy-mcp": 14_225, "github": 11_477})
    return capabilities


def test_overlapping_paper_servers_are_not_both_attached(costed):
    """Both share the intents paper/arxiv/literature. Attaching both bought one
    capability twice at ~9.7k tokens/turn — measured, and the reason this rule exists."""
    routed = costed.route("find an arxiv paper in the literature about agents")
    both = {"paper-search-mcp", "scientific-papers"} & set(routed)
    assert len(both) == 1, f"exactly one paper server should be routed, got {both}"


def test_on_a_tie_the_cheaper_schema_wins(costed):
    """Same score, so the only thing left to decide on is what it costs every turn."""
    routed = costed.route("find an arxiv paper in the literature")
    assert "paper-search-mcp" in routed, "the cheaper of the two overlapping servers"


def test_the_best_match_rides_even_when_expensive(costed):
    """github is 11,477 tokens/turn, but refusing a genuinely-needed tool costs a whole extra
    waking, which is dearer than the schema. The budget governs PILING ON, not the best
    match. 'pull request' is a phrase — somebody deliberately asking about GitHub."""
    assert "github" in costed.route("look at the pull request in that github repository")


def test_budget_stops_additional_servers_piling_on(costed):
    """One broad question used to attach four servers at once — that is the real failure."""
    routed = costed.route("find a github repository with an arxiv paper on symbolic "
                          "algebra and tell me what do we know about it already")
    extra = [n for n in routed if n not in capabilities.CORE_SERVERS]
    assert len(extra) >= 1, "the best match must still be attached"
    after_first = sum(costed.turn_cost(n) for n in extra[1:])
    assert after_first <= capabilities.ROUTED_SCHEMA_BUDGET


def test_one_common_word_cannot_attach_an_expensive_server(costed):
    """MEASURED: sympy-mcp was 14,225 tokens/turn and its intents included bare 'solve',
    so an ordinary English sentence cost 227,600 tokens of schema over 16 turns. (That
    server is closed to Fred since 2026-11-28; the rule is shown on github, 11,477.)"""
    assert "github" not in costed.route("can you check that repository for me?")
    assert "github" in costed.route("look at the pull request in that github repository")


def test_overlapping_keywords_are_one_piece_of_evidence(costed):
    """'repo' is a substring of 'repository' — matching both scored 2 and was enough to
    attach github at 11,477 tokens/turn on one ambiguous word."""
    assert "github" not in costed.route("check that repository")
    assert "github" in costed.route("that github repository, check the commit history")


def test_an_explicit_request_overrides_the_budget(costed):
    """A request is a decision Fred made, not a keyword guess — it is honored."""
    routed = costed.route("anything", requested=["github"])
    assert "github" in routed


def test_routed_schema_stays_within_budget(costed):
    """The whole point: the spend is decided at ATTACH time, by code, before the model runs."""
    routed = costed.route("paper arxiv literature symbolic integral github repository "
                          "lesson pattern what do we know")
    extra = [n for n in routed if n not in capabilities.CORE_SERVERS]
    assert sum(costed.turn_cost(n) for n in extra) <= capabilities.ROUTED_SCHEMA_BUDGET


def test_unknown_server_is_not_assumed_free(costed):
    """An unmeasured server must cost something, or it slips past the budget."""
    assert costed.turn_cost("a-server-nobody-measured") == capabilities.DEFAULT_TURN_COST
    assert capabilities.DEFAULT_TURN_COST > 0
