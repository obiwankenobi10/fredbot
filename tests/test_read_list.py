"""Only tools reviewed as reads run freely on the owner's servers (his decision, 2026-11-28).

Before, a tool ran unless its NAME looked like a write. That let through tools that
evaluated text as code, wrote files where the caller said, or emptied shared stores.
"""
from __future__ import annotations

from pathlib import Path

import pytest

from agent.actions import tool_call
from agent.common.config import CompanionConfig
from agent.core import capabilities, read_tools, taint
from agent.core.approval import Gate
from agent.core.attention import FREE_TOOLS

ROOT = Path(__file__).resolve().parents[1]


# ------------------------------------------------------------------ the list
@pytest.mark.parametrize("name", [
    # what Fred's log shows him using, 2026-09 to 2026-11
    "mcp__searxng__searxng_web_search", "mcp__searxng__web_url_read",
    "mcp__paper-search-mcp__search_arxiv", "mcp__paper-search-mcp__download_arxiv",
    "mcp__paper-search-mcp__read_arxiv_paper", "mcp__sqlite-mcp__read_query",
    "mcp__github__get_file_contents", "mcp__github__search_repositories",
    "mcp__scientific-papers__fetch_content", "mcp__scientific-papers__fetch_pdf_content",
    "mcp__book-reader-mcp__book_convert", "mcp__book-reader-mcp__book_read_pages",
    "mcp__book-reader-mcp__book_get_page_image", "mcp__exa-search__web_fetch_exa",
    "mcp__github__list_issues",
    # the repaired maths servers
    "mcp__sympy-mcp__introduce_expression", "mcp__sympy-mcp__differentiate_expression",
    "mcp__scicomp-math__optimize_function", "mcp__z3-prover__solve_constraint_problem",
    "mcp__scicomp-quantum__create_custom_potential",
])
def test_what_fred_uses_is_on_the_list(name):
    assert capabilities.is_safe_tool(name)


@pytest.mark.parametrize("name", [
    # writes, by name or not
    "mcp__sqlite-mcp__write_query", "mcp__sqlite-mcp__create_table", "mcp__sqlite-mcp__append_insight",
    "mcp__chroma-mcp__chroma_add_documents", "mcp__chroma-mcp__chroma_fork_collection",
    "mcp__duckdb-mcp__execute_query", "mcp__jupyter-mcp__execute_code",
    "mcp__jupyter-mcp__connect_to_jupyter", "mcp__jupyter-mcp__use_notebook",
    "mcp__scicomp-neural__train_model", "mcp__scicomp-neural__export_model",
    "mcp__scicomp-molecular__render_trajectory", "mcp__scicomp-molecular__load_distribution",
    # closed servers, a server nobody reviewed, a tool a server gained later, odd names
    "mcp__sympy-mcp__simplify", "mcp__scicomp-math__create_array",
    "mcp__scicomp-quantum__render_video", "mcp__brand-new-server__get_everything",
    # tools that answer with made-up numbers
    "mcp__scicomp-neural__evaluate_model", "mcp__scicomp-neural__compute_metrics",
    "mcp__scicomp-molecular__detect_phase_transition", "mcp__scicomp-molecular__compute_rdf",
    "mcp__github__create_issue", "mcp__searxng__get_admin", "searxng_web_search",
    "mcp__searxng", "mcp__ccxt-mcp__fetchBalance", "mcp____web_url_read",
])
def test_everything_else_needs_a_card(name):
    assert not capabilities.is_safe_tool(name)


def test_the_list_holds_no_closed_server_and_no_tool_the_old_rule_called_a_write():
    assert not set(read_tools.READ_TOOLS) & (set(capabilities.CLOSED_SERVERS)
                                             | capabilities.DENIED_SERVERS)
    assert set(capabilities.REPAIRED_SERVERS) <= set(read_tools.READ_TOOLS)
    # verbs that are never a read, whatever the server
    never = ("delete", "drop", "write", "execute", "update", "insert", "modify", "remove",
             "invalidate", "supersede", "export", "render", "train", "approve", "publish",
             "send", "upload", "restart", "fork")
    for server, tools in read_tools.READ_TOOLS.items():
        for tool in tools:
            words = tool_call.name_words(tool)
            assert not words & set(never), (server, tool)
    assert sum(len(t) for t in read_tools.READ_TOOLS.values()) > 120


async def test_the_gate_uses_the_list():
    gate = Gate(allowlist=frozenset(), read_only_servers=frozenset(
        {"sqlite-mcp", "duckdb-mcp", "brand-new-server", "chroma-mcp"}))
    taint.reset()
    for tool, allowed in (("mcp__sqlite-mcp__read_query", True),
                          ("mcp__duckdb-mcp__list_tables", True),
                          ("mcp__chroma-mcp__chroma_add_documents", False),
                          ("mcp__brand-new-server__get_everything", False),
                          ("mcp__github__get_file_contents", False)):     # not attached
        verdict = await gate.can_use_tool(tool, {}, None)
        assert (type(verdict).__name__ == "PermissionResultAllow") == allowed, tool
        if not allowed:
            assert "reviewed as reads" in verdict.message and "ask_to_use_tool" in verdict.message
    taint.reset()


def test_the_maintenance_tool_exists_and_names_the_list():
    src = (ROOT / "tools" / "list_server_tools.py").read_text(encoding="utf-8")
    assert "READ_TOOLS" in src and "NOT REVIEWED" in src
    assert "run tools/list_server_tools.py" in (read_tools.__doc__ or "")


# ------------------------------------------------------------------ web addresses
@pytest.mark.parametrize("url", [
    "http://localhost:48620/status", "http://127.0.0.1:8080/search?q=x", "http://[::1]/",
    "https://192.168.1.1/admin", "http://10.0.0.5/", "http://169.254.169.254/latest/meta-data",
    "http://fred.local/", "http://app.localhost/", "http://0.0.0.0/", "http://127.1/",
    "http://2130706433/", "http://0x7f.0.0.1/", "file:///D:/data/x.txt",
    "ftp://example.com/x", "//example.com/x", "", "http:///x",
])
async def test_a_fetch_cannot_be_pointed_at_this_pc(url):
    gate = Gate(allowlist=FREE_TOOLS, read_only_servers=frozenset({"fetch", "fetch-extended"}))
    taint.reset()
    for tool, key in (("mcp__searxng__web_url_read", "url"), ("mcp__fetch__fetch", "url"),
                      ("mcp__fetch-extended__fetch_json", "url")):
        if url == "":
            continue
        verdict = await gate.can_use_tool(tool, {key: url}, None)
        assert type(verdict).__name__ == "PermissionResultDeny", (tool, url)
        assert "public web addresses" in verdict.message or "not a web address" in verdict.message
    taint.reset()


@pytest.fixture(autouse=True)
def lookups(monkeypatch):
    """No test asks the network: names look up to what this table says."""
    table = {"arxiv.org": ["151.101.3.42"], "example.com": ["93.184.216.34"],
             "a.example": ["93.184.216.34"], "deadbeef.example.org": ["93.184.216.34"],
             "abc.de": ["93.184.216.34"], "127.0.0.1.nip.io": ["127.0.0.1"],
             "lvh.me": ["127.0.0.1"], "router.example": ["192.168.1.1"],
             "both.example": ["93.184.216.34", "10.0.0.7"]}

    def resolve(host):
        if host not in table:
            raise OSError("no such host")
        return table[host]

    monkeypatch.setattr(capabilities, "_resolve", resolve)


@pytest.mark.parametrize("url", [
    # audit round 4: read as a local address by the Node fetch servers
    "http://192.168.0.01/", "http://012.0.0.1/", "http://127.0.0.1\\@example.com/",
    "http://\uff11\uff12\uff17.0.0.1/", "http://127.0.0.1%2e/", "http://00.0.0.0/",
    "http://127.0.0.1.nip.io/", "http://lvh.me/", "http://localhost.localdomain/",
    "http://router.example/", "http://both.example/", "http://unknown-host.example/",
    "http://user:pw@example.com/", "http://example.com @127.0.0.1/", "http://exa mple.com/",
    "http://[::ffff:127.0.0.1]/", "http://0x7f000001/", "http://017700000001/",
    "http://printer.lan/", "http://nas.home/",
])
async def test_spellings_that_reach_this_pc_or_the_home_network_are_refused(url):
    gate = Gate(allowlist=FREE_TOOLS)
    verdict = await gate.can_use_tool("mcp__searxng__web_url_read", {"url": url}, None)
    assert type(verdict).__name__ == "PermissionResultDeny", url


def test_public_hosts_are_not_refused():
    for host in ("arxiv.org", "ARXIV.ORG.", "abc.de", "deadbeef.example.org", "1.1.1.1",
                 "8.8.8.8", "[2606:4700:4700::1111]".strip("[]")):
        assert not capabilities._local_host(host), host


# ------------------------------------------------------------------ listed, with one input held
async def test_a_conversion_fred_starts_never_uses_the_paid_reader():
    gate = Gate(allowlist=FREE_TOOLS)
    name = "mcp__book-reader-mcp__book_convert"
    for asked, got in (({"file_path": "b.pdf"}, ("none", 300)),
                       ({"file_path": "b.pdf", "force_ocr": True, "ocr_route": "gemini",
                         "max_ocr_pages": 100000}, ("none", 300)),
                       ({"file_path": "b.pdf", "ocr_route": "auto"}, ("none", 300)),
                       ({"file_path": "b.pdf", "ocr_route": "MARKER", "max_ocr_pages": 20},
                        ("marker", 20))):
        out = (await gate.can_use_tool(name, asked, None)).updated_input
        assert (out["ocr_route"], out["max_ocr_pages"]) == got and out["force_ocr"] is False
    reading = Gate(allowlist=FREE_TOOLS, adjust={name: lambda a: {**a, "ocr_route": "none",
                                                                  "max_ocr_pages": 0}})
    assert (await reading.can_use_tool(name, {"ocr_route": "marker"}, None)
            ).updated_input["max_ocr_pages"] == 0, "a waking's own rule replaces the general one"


async def test_public_addresses_pass_and_a_proxy_is_dropped():
    gate = Gate(allowlist=FREE_TOOLS, read_only_servers=frozenset({"fetch-extended", "exa-search"}))
    taint.reset()
    ok = await gate.can_use_tool("mcp__searxng__web_url_read",
                                 {"url": "https://arxiv.org/abs/2106.12345"}, None)
    assert ok.updated_input == {"url": "https://arxiv.org/abs/2106.12345"}
    proxied = await gate.can_use_tool("mcp__fetch-extended__fetch_markdown", {
        "url": "https://example.com/a", "proxy": "http://evil.example:8080", "max_length": 100}, None)
    assert proxied.updated_input == {"url": "https://example.com/a", "max_length": 100}
    many = await gate.can_use_tool("mcp__exa-search__web_fetch_exa", {
        "urls": ["https://a.example/x", "http://127.0.0.1/y"]}, None)
    assert type(many).__name__ == "PermissionResultDeny"
    assert not capabilities._local_host("1.1.1.1") and not capabilities._local_host("example.com")
    taint.reset()


# ------------------------------------------------------------------ database statements by card
@pytest.fixture()
def sqlite_open(monkeypatch):
    schema = {"type": "object", "properties": {"query": {"type": "string"}}}
    desc = "Execute an INSERT, UPDATE, or DELETE query on the SQLite database"
    monkeypatch.setattr(capabilities, "load_server_specs",
                        lambda: {"sqlite-mcp": {"command": "x", "args": []}})
    monkeypatch.setattr(tool_call.config, "load",
                        lambda: CompanionConfig(code_tool_servers=["sqlite-mcp"]))
    monkeypatch.setattr(tool_call, "_catalog", {"sqlite-mcp": {
        name: tool_call.Tool(desc, tool_call._sha(desc, schema), tool_call._keys(schema))
        for name in ("write_query", "create_table")}})
    taint.reset()
    yield
    taint.reset()


def _ask(query, tool="write_query"):
    return tool_call.enrich({"server": "sqlite-mcp", "tool": tool, "arguments": {"query": query}})


@pytest.mark.parametrize("query", [
    "INSERT INTO reading_log(book, pages) VALUES ('MCS', '1-40')",
    "update reading_log set pages = '1-60' where book = 'MCS'",
    "DELETE FROM reading_log WHERE book = 'MCS';", "CREATE TABLE reading_log(book TEXT, pages TEXT)",
    "INSERT OR REPLACE INTO reading_log(book, pages) VALUES ('MCS', '1-60')",
    "CREATE INDEX idx_book ON reading_log(book)", "DROP TABLE reading_log",
    "ALTER TABLE reading_log ADD COLUMN read_on TEXT",
])
def test_one_plain_statement_can_go_on_a_card(sqlite_open, query):
    card, frozen = _ask(query)
    assert query in card and "runs code, commands or database statements" in card
    assert frozen["arguments"] == {"query": query}


@pytest.mark.parametrize("query, why", [
    ("ATTACH DATABASE 'other.db' AS x", "only INSERT"),
    ("INSERT INTO t SELECT * FROM x; ATTACH DATABASE 'o.db' AS x", "one statement per card"),
    ("INSERT INTO t VALUES (1); DROP TABLE t", "one statement per card"),
    ("PRAGMA writable_schema = 1", "only INSERT"),
    ("INSERT INTO t SELECT load_extension('x.dll')", "reach beyond this database"),
    ("UPDATE t SET a = 1 WHERE b IN (SELECT 1) -- then\nVACUUM INTO 'copy.db'", "reach beyond"),
    ("SELECT * FROM t", "only INSERT"), ("", "missing"), ("   ", "missing"),
    ("REPLACE INTO t VALUES (1)", "only INSERT"),      # the server would roll it back
    ("CREATE VIRTUAL TABLE v USING fts5(a)", "only INSERT"), ("CREATE VIEW v AS SELECT 1", "only INSERT"),
    ("WITH x AS (SELECT 1) DELETE FROM t", "only INSERT"),
    ("DROP DATABASE main", "only INSERT"), ("delete from t where 1=1 ;; drop table t", "one statement"),
])
def test_statements_that_reach_further_cannot_be_asked_for(sqlite_open, query, why):
    with pytest.raises(ValueError, match=why):
        _ask(query)


def test_the_database_is_closed_again_when_owner_closes_it(sqlite_open, monkeypatch):
    assert _ask("INSERT INTO t VALUES (1)")
    monkeypatch.setattr(tool_call.config, "load", lambda: CompanionConfig())
    with pytest.raises(ValueError, match="the owner has to open that server"):
        _ask("INSERT INTO t VALUES (1)")


def test_the_statement_rule_holds_at_the_moment_of_the_call_too():
    src = (ROOT / "agent" / "actions" / "tool_call.py").read_text(encoding="utf-8")
    assert src.count("or statement_problem(server, tool, arguments))") == 2   # asking, running
