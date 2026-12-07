"""Capability registry — every MCP server the owner has, reachable but not all at once.

Why this exists: an attached MCP server loads ALL its tool schemas into context on EVERY
turn, used or not. Measured on this machine: searxng +0.9k, book-reader +2.5k,
github +11.5k tokens. Attaching all 34 servers would cost well over 100k
tokens per waking — more than Fred's entire daily energy budget, for a single message.

So "Fred can use any tool" is implemented as: cheap Python picks the relevant few per
waking (by intent, by waking purpose, or because Fred explicitly asked for them last
time), and everything else stays one request away. The model never pays tokens to
discover which tools it needs.

Server definitions are read from one MCP server file in the usual {"mcpServers": {...}}
form: mcp_servers.json in Fred's folder, or the file FRED_MCP_CONFIG names (for example
Claude Desktop's claude_desktop_config.json). A server added there later is reachable
without touching this file. No file = no outside servers: Fred still runs on his own tools.

Safety: attachment is not permission. The approval gate still decides what may be CALLED,
and this module marks write-capable tools so they are denied by default — Fred routes
those through a Class B proposal instead.
"""
from __future__ import annotations

import json
import os
import re
from collections.abc import Callable
from pathlib import Path
from typing import Any

from agent.common import paths
from agent.common.logging_setup import get_logger

LOG = get_logger("companion.capabilities", "agent.log")

DESKTOP_CONFIG = Path(os.environ.get("FRED_MCP_CONFIG") or paths.HOME / "mcp_servers.json")

# Always attached: cheap and near-universally useful (~3.4k tokens combined).
CORE_SERVERS: tuple[str, ...] = ("searxng", "book-reader-mcp")

# Never attached, regardless of intent. ccxt-mcp can place real exchange orders; an
# autonomous agent must not hold a trading tool. The owner can still trade through his own
# sessions — this is about what FRED may reach unattended.
DENIED_SERVERS: frozenset[str] = frozenset({"ccxt-mcp"})

# Four public MCP servers are known to run the text they are given as Python: sympy-mcp
# passes an expression to parse_expr (an expression holding __import__('os') runs),
# scicomp-math and scicomp-quantum call eval() on a function string with the real builtins,
# z3-prover evaluates in an emptied namespace. With one of them attached Fred could run any
# code with no approval. So each of the four is closed to him unless its owner repaired it (for example
# one allow-list validator in front of every such place) and recorded the repair in
# repaired_servers.json in Fred's folder:
#   {"validator": ["<path of the validator>", "<sha256>"],
#    "servers": {"sympy-mcp": ["<path of the repaired file>", "<sha256>"]}}
# A repair inside a pip package or a git checkout disappears without a sign on a reinstall
# or a pull, and the server then starts normally and evaluates text again. So a recorded
# server is open to Fred ONLY while its file and the validator are byte for byte the checked
# ones. Anything else (file changed, moved, upgraded) closes it again until someone has
# looked at it and recorded the new fingerprint.
REPAIRS_FILE: Path = paths.HOME / "repaired_servers.json"
EVALUATING_SERVERS: tuple[str, ...] = ("sympy-mcp", "z3-prover", "scicomp-math",
                                       "scicomp-quantum")


def _load_repairs() -> tuple[tuple[Path, str], dict[str, tuple[Path, str]]]:
    """The recorded validator and repaired files; an empty fingerprint where none is recorded."""
    try:
        raw = json.loads(REPAIRS_FILE.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        raw = {}
    if not isinstance(raw, dict):
        raw = {}
    val = raw.get("validator") or ["", ""]
    validator = (Path(str(val[0])), str(val[1])) if len(val) == 2 else (Path(), "")
    recorded = raw.get("servers") if isinstance(raw.get("servers"), dict) else {}
    servers: dict[str, tuple[Path, str]] = {}
    for name in EVALUATING_SERVERS:
        entry = recorded.get(name)
        servers[name] = ((Path(str(entry[0])), str(entry[1]))
                         if isinstance(entry, list) and len(entry) == 2 else (Path(), ""))
    return validator, servers


VALIDATOR, REPAIRED_SERVERS = _load_repairs()
REPAIR_GONE = ("it runs the text it is given as code unless it was repaired, and no checked "
               "repair of it is recorded (or its file has changed since it was checked), so "
               "it may be running the text it is given as code again. It is closed to you; "
               "tell the owner")
# Servers closed outright, with the reason (none at present).
CLOSED_SERVERS: dict[str, str] = {}
_fingerprints: dict[Path, tuple[int, int, str]] = {}


def _fingerprint(path: Path) -> str:
    """SHA-256 of a file, read again only when its size or time changed; '' if unreadable."""
    import hashlib
    try:
        stat = path.stat()
        seen = _fingerprints.get(path)
        if seen and seen[:2] == (stat.st_mtime_ns, stat.st_size):
            return seen[2]
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        _fingerprints[path] = (stat.st_mtime_ns, stat.st_size, digest)
        return digest
    except OSError:
        return ""


def repair_intact(name: str) -> bool:
    """True when a repaired server's file and the validator are the audited ones."""
    path, wanted = REPAIRED_SERVERS[name]
    if not wanted or not VALIDATOR[1]:
        return False
    return _fingerprint(path) == wanted and _fingerprint(VALIDATOR[0]) == VALIDATOR[1]


def closed_reason(name: str) -> str:
    """Why a server is closed to Fred; '' when it is not."""
    if name in DENIED_SERVERS:
        return "trading and money stay with the owner"
    if name in REPAIRED_SERVERS and not repair_intact(name):
        return REPAIR_GONE
    return CLOSED_SERVERS.get(name, "")


# Cap per waking so a broad question cannot balloon context.
MAX_ROUTED_SERVERS = 3

# ---------------------------------------------------------------- schema cost control
# MEASURED, not estimated (tools/measure_server_costs.py): attaching a server loads its
# whole tool schema, and that is re-sent on EVERY TURN. In a 16-turn waking, searxng +
# book-reader + paper-search + scientific-papers cost 13,466 tokens/turn = ~215k tokens
# of schema alone — 45% of that waking, before Fred read or wrote anything.
#
# This is why a per-waking cost cap was the wrong instrument: the spend is decided at
# ATTACH time, by code, before the model does anything. Route less and it is simply
# cheaper; cap the total and you only refuse work after paying for the schemas.
SERVER_TURN_COST: dict[str, int] = {}
DEFAULT_TURN_COST = 3_000       # unknown server: assume mid-range rather than free


def _load_costs() -> dict[str, int]:
    """Measured per-turn costs, refreshed by tools/measure_server_costs.py."""
    f = paths.STATE_DIR / "server_costs.json"
    try:
        return {k: int(v) for k, v in json.loads(f.read_text(encoding="utf-8")).items()}
    except Exception:  # noqa: BLE001 - never let a missing measurement break routing
        return {}


def turn_cost(name: str) -> int:
    if not SERVER_TURN_COST:
        SERVER_TURN_COST.update(_load_costs())
    return SERVER_TURN_COST.get(name, DEFAULT_TURN_COST)


# Servers answering the same need. At most one is routed per waking: paper-search-mcp
# and scientific-papers share the intents "paper"/"arxiv"/"literature", so a single
# paper question used to attach both and pay ~9.7k tokens/turn for one capability.
OVERLAP_GROUPS: tuple[frozenset[str], ...] = (
    frozenset({"paper-search-mcp", "scientific-papers"}),
)

# Token budget for ADDITIONAL routed servers, per turn. The single best-matching server
# is always attached — otherwise a genuinely-needed expensive tool would be refused and
# Fred would burn a whole extra waking asking for it. The budget exists to stop PILING
# ON, which is the actual failure: one broad question attaching four servers at once.
ROUTED_SCHEMA_BUDGET = 6_000

# Above this, a server is expensive enough that one common word is not enough evidence.
# Measured example: sympy-mcp costs 14,225 tokens/turn and its intents included the bare
# word "solve" — so "can you help me solve this problem?" attached 227,600 tokens of
# schema across a 16-turn waking, for a question containing no mathematics at all.
EXPENSIVE_TURN_COST = 6_000


def _distinct_hits(matched: list[str]) -> list[str]:
    """Drop keywords contained in another match — that is one piece of evidence, not two.

    "repo" is a substring of "repository", so `check that repository` matched both and
    scored 2, which was enough to attach github at 11,477 tokens/turn on the strength of
    a single ambiguous word.
    """
    return [kw for kw in matched
            if not any(kw != other and kw in other for other in matched)]


def _is_strong(keyword: str) -> bool:
    """Multi-word phrases are deliberate; single common words are accidents.

    "pull request" is somebody asking about GitHub. "solve" is ordinary English.
    Both are one keyword hit, and only one of them is evidence.
    """
    return " " in keyword

# Tool-name patterns that mutate state or spend money. Until 2026-11-28 this pattern WAS
# the rule (anything not matching it ran). It is now only a hint for reviewing new tools
# (looks_like_write); what runs freely is decided by the list in read_tools.py.
WRITE_TOOL_RE = re.compile(
    r"(write|create|delete|remove|drop|insert|update|modify|edit|set_|put_|post_|send|"
    r"execute|run_query|order|buy|sell|trade|withdraw|deposit|transfer|approve|publish|"
    # 2026-11-28 (audit): these passed as "reads" and take things away from stores the owner
    # shares with other programs (a shared store, a notebook's kernel).
    # None had been used by Fred. Still open, his decision: store / add / ingest / ask /
    # download / convert, which Fred does use (see OPERATIONS.md).
    r"invalidate|supersede|decay|consolidate|restart|"
    # Same audit, second round: tools that write a file at a path the caller names, start
    # long GPU jobs, or put documents into a shared store, and passed as reads. None used.
    r"export|render|plot_|train|tune|fork|add_documents|append|connect_to|use_notebook)",
    re.I)

# ---------------------------------------------------------------- input rules
# A read tool whose input decides WHERE on disk something is written is narrowed by the
# gate in every waking (approval.Gate.adjust): rule(input) returns the input to run with,
# or a sentence that refuses the call.
#
# paper-search-mcp writes f"{save_path}/{paper_id}.pdf" with both taken from the caller
# and neither cleaned (audit, 2026-11-28): a paper id of "../../Documents/x" overwrote any
# .pdf on the PC with whatever arXiv returned for it. Fred uses these tools daily, so they
# stay his, with the folder fixed and the id held to the shape of an id.
PAPER_FOLDER = "papers"         # under Fred's workspace
_PAPER_ID_RE = re.compile(r"^[A-Za-z0-9.\-]{1,60}(?:/[A-Za-z0-9.\-]{1,60})?$")


def paper_file_rule(args: dict[str, Any]) -> dict[str, Any] | str:
    paper_id = str(args.get("paper_id", "")).strip()
    if not _PAPER_ID_RE.match(paper_id) or ".." in paper_id:
        return ("refused: that is not a paper id (letters, digits, dots, hyphens and at "
                "most one slash, e.g. 2106.12345 or 10.1101/2024.01.01.123456)")
    folder = paths.WORKSPACE_DIR / PAPER_FOLDER
    folder.mkdir(parents=True, exist_ok=True)
    return {**args, "paper_id": paper_id, "save_path": str(folder)}


# A tool that fetches a URL the caller names may not be pointed at this PC or the home
# network: Fred's own control port, the local search engine and anything else listening
# there answer to whoever asks from inside. (A public name that resolves to a local
# address is not caught here; the servers do the lookup.) The proxy input of the fetch
# tools is dropped: it would send the request through a host the caller picks.
URL_KEYS: tuple[str, ...] = ("url", "urls", "document_url", "decision_url")


def _resolve(host: str) -> list[str]:
    """Every address a name stands for (tests replace this; it is the only lookup)."""
    import socket
    return sorted({info[4][0] for info in socket.getaddrinfo(host, None)})


def _local_host(host: str) -> bool:
    """True unless the host is plainly a public one.

    The fetch servers are Node programs, and Node reads addresses more generously than
    Python (audit, 2026-11-28: 012.0.0.1 is 10.0.0.1 there, 192.168.0.01 the router,
    full-width digits are digits). So the host must be a plain name of a-z, 0-9, dot and
    hyphen; a host whose last part is a number must be an address written the strict way;
    and whatever the name looks up to must be public (which also covers public names that
    point at 127.0.0.1). A name that cannot be looked up is refused. Not covered: a name
    that changes its answer between this lookup and the server's.
    """
    import ipaddress
    try:
        host = host.strip().rstrip(".").encode("idna").decode("ascii").lower()
    except (UnicodeError, ValueError):
        return True
    if not host or not re.fullmatch(r"[a-z0-9.\-:]+", host):
        return True
    if host == "localhost" or host.endswith((".localhost", ".local", ".internal",
                                             ".localdomain", ".lan", ".home")):
        return True
    last = host.rsplit(".", 1)[-1]
    if ":" in host or re.fullmatch(r"0x[0-9a-f]*|[0-9]+", last):
        try:
            return not ipaddress.ip_address(host).is_global      # strict: no 012, no 0x7f
        except ValueError:
            return True
    try:
        found = _resolve(host)
        return not found or any(not ipaddress.ip_address(a.split("%")[0]).is_global
                                for a in found)
    except (OSError, ValueError):
        return True


def url_rule(args: dict[str, Any]) -> dict[str, Any] | str:
    from urllib.parse import urlsplit
    refusal = ("refused: only plain public web addresses (http or https); this PC and the "
               "home network are not reachable this way")
    for key in URL_KEYS:
        value = args.get(key)
        for url in (value if isinstance(value, list) else [value] if value else []):
            url = str(url).strip()
            # a backslash, a blank or a control character is read differently by different
            # programs; user:password@ in front of a host is how one host passes for another
            if re.search(r"[\\\s\x00-\x1f]", url):
                return refusal
            try:
                parts = urlsplit(url)
                host = parts.hostname or ""
            except ValueError:
                return "refused: that is not a web address"
            if (parts.scheme not in ("http", "https") or "@" in parts.netloc
                    or "%" in parts.netloc or _local_host(host)):
                return refusal
    return {k: v for k, v in args.items() if k != "proxy"}


# Listed as reads, with one input each that would make them more than a read.
def book_convert_rule(args: dict[str, Any]) -> dict[str, Any]:
    """A conversion Fred starts himself never uses the paid page reader (ocr_route auto or
    gemini) and never redoes a whole book: the free local reader (marker) or none. Paid
    page reading for a scanned book is asked for by card."""
    route = "marker" if str(args.get("ocr_route", "")).strip().lower() == "marker" else "none"
    try:
        pages = max(0, min(int(args.get("max_ocr_pages", 300)), 300))
    except (TypeError, ValueError):
        pages = 300
    return {**args, "force_ocr": False, "ocr_route": route, "max_ocr_pages": pages}


INPUT_RULES: dict[str, Callable[[dict[str, Any]], dict[str, Any] | str]] = {
    f"mcp__paper-search-mcp__{verb.format(source)}": paper_file_rule
    for verb in ("download_{}", "read_{}_paper")
    for source in ("arxiv", "biorxiv", "medrxiv", "pubmed")}
INPUT_RULES.update({name: url_rule for name in (
    "mcp__searxng__web_url_read", "mcp__fetch__fetch", "mcp__exa-search__web_fetch_exa",
    "mcp__scientific-papers__fetch_pdf_content",
    "mcp__fetch-extended__fetch_html", "mcp__fetch-extended__fetch_json",
    "mcp__fetch-extended__fetch_markdown", "mcp__fetch-extended__fetch_readable",
    "mcp__fetch-extended__fetch_txt", "mcp__fetch-extended__fetch_youtube_transcript")})
# Every book-reader tool that takes a file path goes through the same door as Fred's own
# file tools. Until 2026-12-02 the server checked only that the file existed: with the
# book reader attached (it always is) any .pdf, .docx, .xlsx or .html on the PC could be
# read by its path, private folders and recovery documents included, without any mark.
BOOK_PATH_TOOLS: tuple[str, ...] = (
    "book_convert", "book_info", "book_toc", "book_search", "book_read_pages",
    "book_extract_math", "book_get_figure", "book_get_image", "book_get_page_image")


def path_rule(args: dict[str, Any]) -> dict[str, Any] | str:
    """An outside tool's file_path must be a file Fred may read (pc_tools._read_path): a
    closed place or a secret name is refused, and a file of the wide zone marks the
    conversation like any other reading of it."""
    from agent.core import pc_tools
    raw = str(args.get("file_path") or "").strip()
    if not raw:
        return args
    try:
        target, _wide = pc_tools._read_path(raw)
    except pc_tools.PcToolError as e:
        return f"refused: {e}"
    return {**args, "file_path": str(target)}


def _both(first: Callable[[dict[str, Any]], dict[str, Any] | str],
          second: Callable[[dict[str, Any]], dict[str, Any] | str],
          ) -> Callable[[dict[str, Any]], dict[str, Any] | str]:
    """Two input rules as one: the second sees what the first let through."""
    def rule(args: dict[str, Any]) -> dict[str, Any] | str:
        ruled = first(args)
        return ruled if isinstance(ruled, str) else second(ruled)
    return rule


INPUT_RULES.update({f"mcp__book-reader-mcp__{name}": path_rule for name in BOOK_PATH_TOOLS})
INPUT_RULES.update({
    "mcp__book-reader-mcp__book_convert": _both(path_rule, book_convert_rule),
})

# ---------------------------------------------------------------- carry-out guard
# Since 2026-12-02 Fred may read files outside his two project roots (pc_tools, the wide
# zone). A private file, an instruction planted in a page or in the file itself, and a tool
# that sends text the model composes to an address outside the PC: together that is how a
# file's content leaves the PC. So while a conversation holds such a file (taint.private),
# the gate refuses the tools below (approval.Gate._allow). One call of one of them can
# still run after the owner's tap on a card that shows its whole input (ask_to_use_tool).
#
# Refused: every tool that takes a web address (the address is free text), the tools that
# send a prompt to an outside model or service.
# Left open, by decision: searching by words (searxng, exa, papers, X), github_read and
# the GitHub server. Their requests reach a search engine or GitHub, never a host the
# author of a page controls; closing them would stop Fred from looking anything up after
# reading a file of the owner's, which is the ordinary thing to do with one.
# Servers whose tools send the prompt they are given to an outside model or service, by
# server name. None ships configured: add the name of any such server you attach.
OUTSIDE_PROMPT_SERVERS: frozenset[str] = frozenset()
CARRY_OUT_TOOLS: frozenset[str] = frozenset(
    name for name, rule in INPUT_RULES.items() if rule is url_rule) | frozenset({
        # A bet's note holds an address that the bet check fetches later (resolvers.py).
        "mcp__companion__register_bet"})
CARRY_OUT_REFUSAL = (
    "refused: in this conversation you read a file from outside your two project folders, "
    "and this tool sends text to an address outside the PC, which could carry that file's "
    "content out. Searching by words, GitHub reading and everything on the PC still work. "
    "If this one call is needed, ask the owner with ask_to_use_tool: he sees its whole input on "
    "a card and decides with a tap. Or do it in a waking that has read no such file.")
# Relays (audit, 2026-12-02): tools that put text where LATER wakings or the owner read
# it without knowing where it came from. Under the mark, what they would store could be
# the file's content, and the waking that reads it back has the web. So they are refused
# too. Three ways of keeping things stay open, because the mark travels with them: a
# memory (remember: labelled, and recalled with the mark), a file in the workspace
# (write_file: reading it later sets the mark) and a waking Fred schedules (it starts
# with the mark).
RELAY_TOOLS: frozenset[str] = frozenset({
    # in every later prompt
    "mcp__companion__update_goals", "mcp__companion__update_user_model",
    "mcp__companion__update_persona", "mcp__companion__record_idea",
    # read back by later wakings and by the owner, who do not see the mark
    "mcp__companion__queue_source",
    # round 2: the detail of a closed find is written into its file; a proposal,
    # a skill, a code change and a critique's commitment are shown in later prompts or
    # become text and code Fred follows
    "mcp__companion__close_queue_item", "mcp__companion__propose_change",
    "mcp__companion__draft_skill", "mcp__companion__stage_code_change",
    "mcp__companion__record_critique"})
RELAY_REFUSAL = (
    "refused: in this conversation you read a file from outside your two project folders, "
    "and this tool stores text where later wakings or the owner read it without "
    "knowing where it came from. What you learned can be kept with remember or in a "
    "workspace file (write_file): both keep the mark. Do this step in a conversation that "
    "has read no such file, from what you remembered.")


def carries_out(tool_name: str) -> bool:
    """True for a tool that sends text the model composes to an address outside the PC."""
    parts = tool_name.split("__")
    return tool_name in CARRY_OUT_TOOLS or (
        len(parts) >= 3 and parts[0] == "mcp" and parts[1] in OUTSIDE_PROMPT_SERVERS)


def private_refusal(tool_name: str) -> str:
    """Why this tool may not run while the conversation holds a wide-zone file; '' if it may."""
    if carries_out(tool_name):
        return CARRY_OUT_REFUSAL
    return RELAY_REFUSAL if tool_name in RELAY_TOOLS else ""


# Routing keywords per server. Matching is on the message plus the waking purpose.
SERVER_INTENTS: dict[str, tuple[str, ...]] = {
    "paper-search-mcp": ("paper", "arxiv", "preprint", "study", "publication", "pubmed",
                         "literature", "citation"),
    "scientific-papers": ("paper", "arxiv", "journal", "literature"),
    "sympy-mcp": ("symbolic", "algebra", "derivative", "integral", "equation", "solve",
                  "simplify", "calculus"),
    "z3-prover": ("prove", "theorem", "satisfiab", "constraint", "smt", "formal"),
    "scicomp-math": ("numerical", "matrix", "linear algebra", "optimization", "ode"),
    "scicomp-neural": ("neural net", "deep learning", "training run", "backprop"),
    "scicomp-quantum": ("quantum",),
    "scicomp-molecular": ("molecul", "chemistry", "protein"),
    "github": ("github", "repository", "repo", "pull request", "commit history", "open source"),
    "sqlite-mcp": ("sqlite", "discoveries db", "query the database"),
    "duckdb-mcp": ("duckdb", "analytics query", "parquet"),
    "chroma-mcp": ("vector store", "embedding", "semantic search", "chroma"),
    "jupyter-mcp": ("notebook", "jupyter", "kernel"),
    "sequential-thinking": ("think step by step", "sequential thinking", "decompose"),
    "exa-search": ("semantic web search", "exa", "find similar pages"),
    "fetch-extended": ("fetch page", "youtube transcript", "scrape", "readable"),
    "fetch": ("fetch url",),
}


def load_server_specs() -> dict[str, dict[str, Any]]:
    """Read MCP server definitions from the MCP server file (single source of truth)."""
    try:
        raw = json.loads(DESKTOP_CONFIG.read_text(encoding="utf-8-sig"))
    except FileNotFoundError:
        return {}      # no outside servers configured: Fred runs on his own tools
    except (OSError, json.JSONDecodeError) as e:
        LOG.error("could not read MCP registry: %s", e)
        return {}
    specs: dict[str, dict[str, Any]] = {}
    for name, s in (raw.get("mcpServers") or {}).items():
        if closed_reason(name) or not s.get("command"):
            continue
        spec: dict[str, Any] = {"command": s["command"], "args": list(s.get("args") or [])}
        if s.get("env"):
            spec["env"] = dict(s["env"])  # API keys stay here; never logged, never in prompts
        specs[name] = spec
    return specs


def available_server_names() -> list[str]:
    """Names Fred may request — for showing it what exists without loading anything."""
    return sorted(load_server_specs())


def is_safe_tool(tool_name: str) -> bool:
    """True when a tool (mcp__<server>__<tool>) is on the reviewed list of read tools of
    its server (agent/core/read_tools.py). Since 2026-11-28 a name that merely does not
    look like a write is no longer enough: unknown means ask, never allow."""
    from agent.core.read_tools import is_read
    parts = tool_name.split("__")
    return len(parts) >= 3 and parts[0] == "mcp" and is_read(parts[1], "__".join(parts[2:]))


def looks_like_write(tool: str) -> bool:
    """The old name rule, kept as a hint for whoever reviews a new tool
    (tools/list_server_tools.py). It decides nothing."""
    return bool(WRITE_TOOL_RE.search(tool))


def route_chat(text: str, requested: list[str] | None = None) -> dict[str, dict[str, Any]]:
    """The servers for one message from the owner: route() with the chat purpose.

    Whatever this returns is BOTH what gets attached and what the gate treats as attached
    (the caller builds mcp_servers and read_only_servers from the same dict). Until
    2026-12-02 the chat added a server to the attached ones only: its read tools were
    then refused, because the gate did not know the server was there.
    """
    return route(text, purpose="chat", requested=requested)


def route(text: str, purpose: str = "", requested: list[str] | None = None,
          max_servers: int = MAX_ROUTED_SERVERS) -> dict[str, dict[str, Any]]:
    """Pick which MCP servers to attach for this waking. Pure Python — costs no tokens.

    Args:
        text: The message or task text driving this waking.
        purpose: Waking purpose tag (e.g. 'research'), also matched against intents.
        requested: Servers Fred explicitly asked for last waking; honored first.
        max_servers: Cap on ROUTED servers (core servers are always added on top).

    Returns:
        {server_name: spec} ready for ClaudeAgentOptions.mcp_servers.
    """
    specs = load_server_specs()
    haystack = f"{text or ''} {purpose or ''}".lower()
    chosen: list[str] = []

    for name in (requested or []):
        if name in specs and name not in chosen:
            chosen.append(name)

    scored: list[tuple[int, str]] = []
    for name, keywords in SERVER_INTENTS.items():
        if name in specs and name not in chosen and name not in CORE_SERVERS:
            matched = _distinct_hits([kw for kw in keywords if kw in haystack])
            if not matched:
                continue
            # Cost-proportional evidence: the dearer the schema, the more it must earn.
            if turn_cost(name) > EXPENSIVE_TURN_COST:
                strong = any(_is_strong(kw) for kw in matched)
                if not strong and len(matched) < 2:
                    LOG.info("capabilities: %s not attached — only %r matched, and it "
                             "costs %s tokens/turn", name, matched[0],
                             f"{turn_cost(name):,}")
                    continue
            scored.append((len(matched), name))

    # Best score first; on a tie the CHEAPER schema wins, since both answer the question
    # equally well and one of them costs multiples of the other on every turn.
    scored.sort(key=lambda hn: (-hn[0], turn_cost(hn[1]), hn[1]))
    spent = 0
    covered: list[frozenset[str]] = []
    for hits, name in scored:
        if len(chosen) >= max_servers + len(requested or []):
            break
        group = next((g for g in OVERLAP_GROUPS if name in g), None)
        if group is not None and group in covered:
            LOG.info("capabilities: skipped %s (%s already covers it, saving %s tokens/turn)",
                     name, sorted(group - {name})[0], f"{turn_cost(name):,}")
            continue
        cost = turn_cost(name)
        # The best match always rides: refusing it costs a whole extra waking, which is
        # more expensive than the schema. The budget governs everything after it.
        if chosen and spent + cost > ROUTED_SCHEMA_BUDGET:
            LOG.info("capabilities: skipped %s (%s tokens/turn would exceed the %s budget "
                     "for additional servers)", name, f"{cost:,}",
                     f"{ROUTED_SCHEMA_BUDGET:,}")
            continue
        spent += cost
        chosen.append(name)
        if group is not None:
            covered.append(group)

    attached = {n: specs[n] for n in chosen if n in specs}
    for core in CORE_SERVERS:
        if core in specs:
            attached[core] = specs[core]
    if chosen:
        total = sum(turn_cost(n) for n in attached)
        LOG.info("capabilities routed: %s (requested=%s) — %s tokens/turn of schema",
                 chosen, requested or [], f"{total:,}")
    return attached
