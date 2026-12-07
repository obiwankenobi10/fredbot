"""One call of a tool on one of the owner's MCP servers, run after his tap. Kind: use_tool.

WHY: Fred reaches every server on the owner's machine, but a tool that writes, sends or spends
was refused there with no way to ask (agent/core/capabilities.py marks them by name).
the design decision, 2026-11-28: such a tool may run after his tap on a card.

What his tap covers, and how the code keeps it to that:
  - ONE call, of one named tool on one named server, with exactly the input printed on
    his card. The input is frozen when Fred asks. Nothing he could not read runs: the card
    is one Telegram message, the input is at most MAX_ARGS_CHARS and MAX_INPUT_LINES, every
    line of it carries a bar, its top-level names are plain ASCII names that the tool's own
    schema declares, and it holds only visible characters.
  - Code runs it (run(), from the approval broker), never the model. Fred gets no
    write-capable tool and cannot change the input after asking. A file Fred can write is
    refused as input: its content would not be on the card and could change after it.
  - The card names the server and the tool in the gate's words and quotes the SERVER's own
    description of the tool, fetched by code (never Fred's summary of it). If the tool's
    description or input schema changed between asking and tapping, nothing runs.
  - A tap only, never words, and never from a list (approval.IRREVERSIBLE_KINDS,
    CARD_ONLY_KINDS): a list shows a name, only the card shows the input.
  - Never, tap or no tap: the trading server (capabilities.DENIED_SERVERS) and any tool
    whose name or description is about orders, payments or transfers.
  - A tool that runs code or database statements can reach anything on the PC, so no card
    can bound it. Such a tool can be asked for only on a server the owner has opened for it
    (config code_tool_servers, empty by default), and its card says what it is.
  - Input that points at Fred's own code, state or safeguards, the owner's Claude
    configuration or credential stores is refused. Paths are resolved first (.., short
    8.3 names, %VARIABLES%, URL escapes). This stops mistakes and plain attempts. It
    cannot see through code that builds a path, which is why code tools are closed.

Audited on 2026-11-28 before it went live; the first version failed that audit (an input
NAME could print a fake last line of the card; a look-alike name plus blank lines showed
one statement and ran another; a list button approved a call it never showed).
"""
from __future__ import annotations

import asyncio
import hashlib
import json
import os
import re
import unicodedata
import urllib.parse
from pathlib import Path
from typing import Any, NamedTuple

from agent.common import config, paths
from agent.common.logging_setup import get_logger
from agent.core import capabilities, taint

LOG = get_logger("companion.tool_call", "agent.log")

KIND = "use_tool"
MAX_ARGS_CHARS = 1500        # the whole input is printed on the card
MAX_INPUT_LINES = 30         # line breaks inside the input
MAX_CARD_BODY = 2600         # with the gate's own lines the card stays one Telegram message
MIN_WHY_CHARS = 30
CONNECT_TIMEOUT = 60         # start the server and list its tools
CALL_TIMEOUT = 180
RESULT_CHARS = 3000          # of the tool's answer kept for Fred
DESCRIPTION_ON_CARD = 500

_NAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.\-]{0,79}$")
_KEY_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_\-]{0,63}$")
_WORD_RE = re.compile(r"[A-Z]+(?![a-z])|[A-Z]?[a-z]+|\d+")

# Money or assets moving, by the tool's NAME. Never run, tap or no tap. The stems match
# anywhere in the name (placeorder, sendTransaction), the words only as whole words.
MONEY_STEMS: tuple[str, ...] = (
    "order", "trade", "trading", "withdraw", "transfer", "payment", "payout", "transaction",
    "wallet", "deposit", "purchase", "checkout", "liquidat", "cashout", "borrow", "margin",
    "redeem", "invoice", "refund", "spend")
MONEY_WORDS: frozenset[str] = frozenset(
    "pay buy sell swap stake unstake bet mint lend charge position positions eth btc usdt "
    "usdc coin coins nft crypto tip donate donation fund bid bridge".split())
MONEY_PHRASES: tuple[str, ...] = (
    "place an order", "place order", "create an order", "execute a trade", "execute trade",
    "withdraw", "send funds", "transfer funds", "make a payment", "on-chain",
    "broadcast a transaction")

# A tool that runs code, commands or database statements, by server, name or description.
CODE_SERVERS: frozenset[str] = frozenset({"jupyter-mcp", *capabilities.CLOSED_SERVERS})
CODE_WORDS: frozenset[str] = frozenset(
    "execute exec eval run shell command commands process script cell code query sql "
    "python notebook kernel".split())
CODE_PHRASES: tuple[str, ...] = ("execute", "eval", "shell", "script", "sql", "run code",
                                 "run a command", "python")

# Characters that take up no room on a phone although their category says "letter" or
# "symbol": Hangul fillers and the braille blank.
FILLERS: frozenset[int] = frozenset({0x115F, 0x1160, 0x3164, 0xFFA0, 0x2800})

# Text in the input that points at what must not be touched this way (lower case, forward
# slashes, after the path clean-up in _normal).
MARKS: tuple[str, ...] = (
    "companionguard", paths.GUARD_DIR.name.lower(), "claude_desktop_config", "appdata/roaming/claude", ".credentials",
    "credentials.json", ".git-credentials", ".netrc", "/.ssh", "id_rsa", "id_ed25519",
    ".pem", ".aws", "approval.py", "policy.py", "supervisor.py", "healthcheck.py",
    "genesis.md", "keyring", "get_password", "cmdkey", "vaultcmd", "credentialmanager",
    "credential locker", "bot_token", ".config/gh", "hosts.yml", "microsoft/credentials",
    "github cli", ".docker/config", ".npmrc", ".pypirc", ".kube",
)
_HOME_NAME = re.escape(paths.HOME.name.lower())
MARK_RES: tuple[re.Pattern[str], ...] = (
    re.compile(r"(?<!\w)\.claude(?![\w])"),                 # .claude, .claude/x, .claude.json
    re.compile(r"(?<!\w)\.env(?!\w)"),
    # Fred's own folder by name: "companion" and whatever the folder he runs from is called.
    re.compile(rf"projects/(?:companion|{_HOME_NAME})/(?!workspace(?:/|$))"),
    re.compile(rf"(?:^|/)(?:companion|{_HOME_NAME})/(?:agent|state|tools|tests|identity|logs|"
               r"tasks|\.git|\.venv|config\.json|supervisor|healthcheck)"),
    re.compile(r"\S*/\S*\w~\d|\w~\d\S*/"),                 # a short 8.3 name in a path
    re.compile(r"(?:[^\s/]+/){2,}[^\s/]*[?*]"),             # a path with wildcards
)
_TOKEN_RE = re.compile(r"""[^\s"'<>|*?,;()\[\]{}=]+""")


class Tool(NamedTuple):
    description: str
    sha: str                          # of description + input schema
    keys: frozenset[str] | None       # input names the schema declares; None = it says none


# server -> {tool: Tool}; filled by code only (learn_tools).
_catalog: dict[str, dict[str, Tool]] = {}


def name_words(tool: str) -> set[str]:
    """createOrder -> {create, order}; write_query -> {write, query}."""
    return {w.lower() for w in _WORD_RE.findall(tool.replace("_", " ").replace("-", " "))}


def moves_money(tool: str, description: str = "") -> bool:
    low = tool.lower()
    if any(stem in low for stem in MONEY_STEMS) or name_words(tool) & MONEY_WORDS:
        return True
    text = " ".join(description.lower().split())
    return any(phrase in text for phrase in MONEY_PHRASES)


def runs_code(server: str, tool: str, description: str = "") -> bool:
    if server in CODE_SERVERS or name_words(tool) & CODE_WORDS:
        return True
    text = description.lower()
    return any(phrase in text for phrase in CODE_PHRASES)


def code_closed(server: str, tool: str, description: str = "") -> str:
    """Why a code-running tool may not be asked for; '' when it may (or runs no code)."""
    if not runs_code(server, tool, description):
        return ""
    try:
        opened = set(config.load().code_tool_servers)
    except Exception:  # noqa: BLE001 - an unreadable setting opens nothing
        opened = set()
    if server in opened:
        return ""
    return (f"'{tool}' on '{server}' runs code or database statements. Such a tool can "
            "reach anything on the PC, so a card cannot bound what it does: the owner has to "
            "open that server for tool calls first (his setting code_tool_servers). Tell "
            "him which server and what for. For a change to your own code use "
            "stage_code_change")


# A database statement asked for by card is one plain statement of a kind the owner can read
# at a glance. Not by card at all: statements that reach other files or change how the
# database behaves (ATTACH would open any other database on the PC, Fred's own included).
_SQL_START = re.compile(
    r"^(insert|update|delete|create\s+table|create\s+(unique\s+)?index|"
    r"alter\s+table|drop\s+table|drop\s+index)\b", re.I)
_SQL_NEVER = re.compile(r"\b(attach|detach|pragma|load_extension|vacuum)\b", re.I)
SQL_TOOLS: dict[str, frozenset[str]] = {"sqlite-mcp": frozenset({"write_query", "create_table"})}


def statement_problem(server: str, tool: str, arguments: dict[str, Any]) -> str:
    """Why a database statement may not go on a card; '' when it may (or is none)."""
    if tool not in SQL_TOOLS.get(server, frozenset()):
        return ""
    query = arguments.get("query")
    if not isinstance(query, str) or not query.strip():
        return "the statement is missing"
    body = query.strip().rstrip(";").strip()
    if ";" in body:
        return ("one statement per card (a ';' inside the statement, even inside a text "
                "value, is refused)")
    if not _SQL_START.match(body):
        # no REPLACE: the server commits only what starts with one of the words above,
        # so a REPLACE would be reported done and rolled back. INSERT OR REPLACE works.
        return ("only INSERT (also INSERT OR REPLACE), UPDATE, DELETE, CREATE TABLE or "
                "INDEX, ALTER TABLE and DROP TABLE or INDEX can be asked for")
    if _SQL_NEVER.search(body):
        return ("ATTACH, DETACH, PRAGMA, VACUUM and load_extension cannot be asked for: "
                "they reach beyond this database")
    return ""


def _strings(value: Any) -> list[str]:
    if isinstance(value, str):
        return [value]
    if isinstance(value, dict):
        return [s for k, v in value.items() for s in (*_strings(str(k)), *_strings(v))]
    if isinstance(value, list):
        return [s for v in value for s in _strings(v)]
    return []


def clean(value: Any) -> Any:
    """The input in composed form (NFC), names and values alike: 'ö' typed as o + two dots
    becomes the one letter. What is shown and what runs are both this form."""
    if isinstance(value, str):
        return unicodedata.normalize("NFC", value)
    if isinstance(value, dict):
        return {clean(k): clean(v) for k, v in value.items()}
    if isinstance(value, list):
        return [clean(v) for v in value]
    return value


def _unreadable(text: str) -> str:
    """Name of the first character the owner could not see on the card, else ''.

    Allowed: line break, tab, the plain space, and letters, digits, punctuation and
    symbols. Everything else is refused: control and format characters, other spaces,
    combining marks and variation selectors (which can carry hidden data), fillers.
    """
    for ch in text:
        if ch in "\n\t ":
            continue
        if unicodedata.category(ch)[0] not in "LNPS" or ord(ch) in FILLERS:
            return f"U+{ord(ch):04X}"
    return ""


def _normal(text: str) -> str:
    """Lower case, forward slashes, no '.' or '..' steps: 'a\\ws\\..\\agent' -> 'a/agent'."""
    text = urllib.parse.unquote(text).lower().replace("\\", "/")
    text = re.sub(r"/+", "/", text)
    text = re.sub(r"/(?:\./)+", "/", text)
    previous = None
    while previous != text:
        previous = text
        text = re.sub(r"[^/\s\"']+/\.\./", "", text, count=1)
    return text


def _inside(path: Path, root: Path) -> bool:
    return path == root or root in path.parents


def _plain(text: str) -> str:
    """A path without the long-path or device prefix (two backslashes, a question mark or a
    dot, a backslash) in front. Windows opens such a path as the plain one, but the
    comparison with Fred's folders would see a different path (2026-12-02, P-04)."""
    unified = text.replace("/", "\\")
    for head in ("\\\\?\\UNC\\", "\\\\.\\UNC\\"):
        if unified.upper().startswith(head):
            return "\\\\" + unified[len(head):]
    for head in ("\\\\?\\", "\\\\.\\"):
        if unified.startswith(head):
            return unified[len(head):]
    return text


def _candidates(value: str) -> list[Path]:
    """Places on disk a string may name: itself and each of its words, with %VARIABLES%,
    ~ and URL escapes expanded, absolute or relative to Fred's folders, fully resolved
    (which also expands short 8.3 names of things that exist)."""
    found: list[Path] = []
    pieces = {value.strip().strip("\"'")}
    pieces.update(_TOKEN_RE.findall(value))
    for piece in pieces:
        for text in {piece, urllib.parse.unquote(piece)}:
            # "…about the agent." is a sentence, not the folder: Windows drops a final dot.
            text = _plain(os.path.expanduser(os.path.expandvars(text)).rstrip(".,;:!?"))
            if not text or len(text) > 400 or not (
                    "/" in text or "\\" in text or re.search(r"\.[A-Za-z0-9]{1,8}$", text)):
                continue
            try:
                if os.path.isabs(text) or re.match(r"^[A-Za-z]:", text):
                    found.append(Path(os.path.realpath(os.path.normpath(text))))
                    continue
                # A file that does not exist yet counts too when its first folder does: a
                # write tool pointed at agent/selfmod/skills/active/new.md or at
                # state/recycle.request names nothing that exists, and creates it (P-04).
                first = re.split(r"[\\/]", text.lstrip(".\\/"), maxsplit=1)[0]
                nested = first and first != text.lstrip(".\\/")
                for base in (paths.HOME, paths.WORK_ROOT, *paths.WRITABLE_ROOTS):
                    joined = Path(os.path.realpath(os.path.normpath(os.path.join(base, text))))
                    if joined.exists() or (nested and (Path(base) / first).exists()):
                        found.append(joined)
            except (OSError, ValueError):
                continue
    return found


def _closed_places() -> list[Path]:
    home = Path.home()
    roaming = Path(os.environ.get("APPDATA", str(home / "AppData" / "Roaming")))
    local = Path(os.environ.get("LOCALAPPDATA", str(home / "AppData" / "Local")))
    places = [paths.GUARD_DIR, home / ".claude", home / ".ssh", home / ".aws",
              home / ".config" / "gh", home / ".docker", home / ".kube", roaming / "Claude",
              roaming / "GitHub CLI", roaming / "Microsoft" / "Credentials",
              local / "Microsoft" / "Credentials"]
    return [Path(os.path.realpath(p)) for p in places]


def _points_at(arguments: dict[str, Any]) -> str:
    """What protected thing the input points at, else ''."""
    strings = _strings(arguments)
    for raw in strings:
        for text in {_normal(raw), _normal(os.path.expandvars(raw))}:
            for mark in MARKS:
                if mark in text:
                    return f"'{mark}'"
            for rule in MARK_RES:
                hit = rule.search(text)
                if hit:
                    return f"'{hit.group(0)}'"
    home, work = Path(os.path.realpath(paths.HOME)), Path(os.path.realpath(paths.WORKSPACE_DIR))
    closed = _closed_places()
    for raw in strings:
        for place in _candidates(raw):
            if _inside(place, home) and not _inside(place, work):
                return f"your own folder outside workspace ({place.name})"
            if any(_inside(place, c) for c in closed):
                return f"a configuration or credential folder ({place.name})"
    return ""


def _own_file(arguments: dict[str, Any]) -> str:
    """Name of a file in the input that Fred himself can write, else ''."""
    roots = [Path(os.path.realpath(r)) for r in paths.WRITABLE_ROOTS]
    for raw in _strings(arguments):
        for place in _candidates(raw):
            if place.is_file() and any(_inside(place, r) for r in roots):
                return place.name
    return ""


def check(server: str, tool: str, arguments: Any) -> str:
    """Why this call may not even be asked for; '' when it may. No I/O but the server
    registry and the file system. Called when Fred asks and again just before it runs."""
    if capabilities.closed_reason(server):
        return f"the server '{server}' is closed to you: {capabilities.closed_reason(server)}"
    if server not in capabilities.load_server_specs():
        return f"there is no server '{server}' (list_capabilities shows the names)"
    if not _NAME_RE.match(tool or ""):
        return "the tool name is not a plain tool name"
    if moves_money(tool):
        return (f"'{tool}' is about orders, payments or transfers by its name: that stays "
                "with the owner and cannot be asked for")
    if not isinstance(arguments, dict):
        return "the input must be a JSON object"
    for key in arguments:
        if not isinstance(key, str) or not _KEY_RE.match(key):
            return ("an input name is not a plain name (letters, digits, _ and - only): "
                    f"{str(key)[:40]!r}")
    try:
        text = json.dumps(arguments, ensure_ascii=False, sort_keys=True)
    except (TypeError, ValueError) as e:
        return f"the input is not plain JSON: {e}"
    if len(text) > MAX_ARGS_CHARS:
        return (f"the input is {len(text):,} characters; only what fits on the owner's card in "
                f"full may run ({MAX_ARGS_CHARS:,}). Make the call smaller")
    strings = _strings(arguments)
    if sum(s.count("\n") for s in strings) > MAX_INPUT_LINES:
        return f"the input has more than {MAX_INPUT_LINES} line breaks; the owner reads it on a phone"
    # On the raw strings: json.dumps would turn a control character into visible escapes.
    hidden = _unreadable("".join(strings))
    if hidden:
        return (f"the input holds a character the owner could not see on the card ({hidden}); "
                "write it with plain visible characters, without emoji")
    target = _points_at(arguments)
    if target:
        return (f"the input points at {target}: your own code, state and safeguards, "
                "the owner's Claude configuration and credential stores cannot be touched this way")
    own = _own_file(arguments)
    if own:
        return (f"the input names a file you can write yourself ('{own}'): its content "
                "would not be on the owner's card and could change after he saw it. Put the "
                "content into the input itself")
    return ""


def _sha(description: str, schema: Any) -> str:
    blob = json.dumps([description, schema], ensure_ascii=False, sort_keys=True, default=str)
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()[:16]


def _keys(schema: Any) -> frozenset[str] | None:
    properties = schema.get("properties") if isinstance(schema, dict) else None
    return frozenset(str(k) for k in properties) if isinstance(properties, dict) else None


def _fits(tool: Tool, name: str, arguments: dict[str, Any]) -> str:
    """Why the input does not fit what the tool declares; '' when it does."""
    if not arguments:
        return ""
    if tool.keys is None:
        return (f"the server does not say what input '{name}' takes, so the owner could not "
                "tell which part of it the tool reads")
    extra = sorted(set(arguments) - tool.keys)
    if extra:
        return (f"'{name}' takes no input named {', '.join(extra)[:120]} (it takes: "
                f"{', '.join(sorted(tool.keys))[:300]})")
    return ""


def _field(obj: Any, name: str) -> Any:
    """A field of an MCP result under its current name or its older camelCase one."""
    if hasattr(obj, name):
        return getattr(obj, name)
    head, *rest = name.split("_")
    return getattr(obj, head + "".join(w.capitalize() for w in rest), None)


class _Session:
    """A fresh stdio connection to one server, closed (server stopped) on exit."""

    def __init__(self, server: str) -> None:
        self.server = server
        self._stack: Any = None
        self.session: Any = None

    async def __aenter__(self) -> Any:
        from contextlib import AsyncExitStack

        from mcp import ClientSession, StdioServerParameters
        from mcp.client.stdio import stdio_client

        spec = capabilities.load_server_specs().get(self.server)
        if spec is None:
            raise RuntimeError(f"there is no server '{self.server}' any more")
        # The server gets its own configured variables on top of the client's minimal
        # defaults (PATH and the like), not everything in Fred's environment.
        env = {str(k): str(v) for k, v in (spec.get("env") or {}).items()} or None
        params = StdioServerParameters(command=spec["command"], args=list(spec["args"]),
                                       env=env)
        self._stack = AsyncExitStack()
        try:
            # The server's own log lines are not Fred's: they go nowhere.
            sink = self._stack.enter_context(open(os.devnull, "w", encoding="utf-8"))
            read, write = await self._stack.enter_async_context(
                stdio_client(params, errlog=sink))
            self.session = await self._stack.enter_async_context(ClientSession(read, write))
            await asyncio.wait_for(self.session.initialize(), CONNECT_TIMEOUT)
        except BaseException:
            await self._stack.aclose()
            raise
        return self.session

    async def __aexit__(self, *exc: Any) -> None:
        await self._stack.aclose()


async def _tools(session: Any) -> dict[str, Tool]:
    found: dict[str, Tool] = {}
    cursor = None
    for _ in range(20):
        if cursor is None:
            request = session.list_tools()
        else:
            from mcp import types
            request = session.list_tools(params=types.PaginatedRequestParams(cursor=cursor))
        page = await asyncio.wait_for(request, CONNECT_TIMEOUT)
        for t in page.tools:
            description = " ".join(str(t.description or "").split())
            schema = _field(t, "input_schema")
            found[t.name] = Tool(description, _sha(description, schema), _keys(schema))
        cursor = _field(page, "next_cursor")
        if not cursor:
            break
    return found


def _leaf(error: BaseException) -> BaseException:
    """The first real error inside a task group's wrapper (its own text says nothing)."""
    while isinstance(error, BaseExceptionGroup) and error.exceptions:
        error = error.exceptions[0]
    return error


async def learn_tools(server: str) -> dict[str, Tool]:
    """Ask the server itself what tools it has (code does this, when Fred asks to use one).
    The result is what enrich() prints on the card and binds the approval to."""
    async def ask() -> dict[str, Tool]:
        async with _Session(server) as session:
            return await _tools(session)

    try:
        found = await asyncio.wait_for(ask(), 2 * CONNECT_TIMEOUT)
    except TimeoutError:
        raise RuntimeError(f"the server '{server}' did not start in time") from None
    except BaseExceptionGroup as group:
        leaf = _leaf(group)
        raise RuntimeError(str(leaf) or type(leaf).__name__) from None
    _catalog[server] = found
    return found


def enrich(payload: dict[str, Any]) -> tuple[str, dict[str, Any]]:
    """Freeze exactly what the owner will be shown. Only server, tool and arguments are taken
    from Fred; everything else on the card comes from the server and from this code."""
    server = str(payload.get("server", "")).strip()
    tool = str(payload.get("tool", "")).strip()
    arguments = clean(payload.get("arguments"))
    problem = check(server, tool, arguments)
    if problem:
        raise ValueError(problem)
    known = _catalog.get(server, {}).get(tool)
    if known is None:
        raise ValueError("ask with ask_to_use_tool: it reads the tool's own description "
                         "from the server first")
    if moves_money(tool, known.description):
        raise ValueError(f"'{tool}' is about orders, payments or transfers by its own "
                         "description: that stays with the owner and cannot be asked for")
    problem = (code_closed(server, tool, known.description) or _fits(known, tool, arguments)
               or statement_problem(server, tool, arguments))
    if problem:
        raise ValueError(problem)
    description = known.description
    read_before = taint.outside()[:6]
    lines = [f"Server: {server}", f"Tool: {tool}"]
    lines.append("What the server says this tool does: "
                 + (f"\"{description[:DESCRIPTION_ON_CARD]}"
                    f"{'…' if len(description) > DESCRIPTION_ON_CARD else ''}\""
                    if description else "(it gives no description)"))
    lines.append("With exactly this input:" if arguments else "With no input.")
    for key in arguments:
        value = arguments[key]
        shown = value if isinstance(value, str) else json.dumps(value, ensure_ascii=False)
        # Every line of the input carries the bar, so a line break inside it cannot pass
        # for a line of the card. (Names are plain ASCII names: check().)
        lines.append(f"  ┃ {key}: " + shown.replace("\n", "\n  ┃   "))
    if runs_code(server, tool, description):
        lines.append("⚠️ This tool runs code, commands or database statements on your PC. "
                     "You opened this server for that. Approve only if you can read what "
                     "the input does.")
    if read_before:
        lines.append("⚠️ Fred asked this after reading outside material in the same "
                     f"conversation ({', '.join(read_before)}). Check that this is his "
                     "idea and yours, not something a page told him to do.")
    card = "\n".join(lines)
    # Telegram counts UTF-16 units, where a letter outside the basic plane is two.
    if len(card.encode("utf-16-le")) // 2 > MAX_CARD_BODY:
        raise ValueError("the card would not fit in one message the owner can read; make the "
                         "input shorter")
    frozen = {"server": server, "tool": tool, "arguments": arguments, "tool_sha": known.sha,
              "tool_description": description[:600], "after_reading": read_before,
              # Asked for while a file from outside the project roots was held: the input
              # may hold its content, and so may the answer. Both keep the label where
              # later prompts show them (context.pending_approvals_text, the runtime's
              # record of the answer).
              "private": taint.private(),
              "card": card}
    return card, frozen


def _answer_text(result: Any) -> str:
    parts: list[str] = []
    for block in getattr(result, "content", None) or []:
        text = getattr(block, "text", None)
        parts.append(text if isinstance(text, str) else f"[{getattr(block, 'type', 'data')}]")
    return "\n".join(parts).strip()


async def run(payload: dict[str, Any]) -> str:
    """Carry out one approved call. Returns the tool's answer (cut to RESULT_CHARS).
    Raises when it may not or could not run: the broker then marks it failed."""
    try:
        return await asyncio.wait_for(_run(payload), CALL_TIMEOUT + 2 * CONNECT_TIMEOUT)
    except TimeoutError:
        raise RuntimeError("the tool did not answer in time; it may or may not have "
                           "taken effect") from None
    except BaseExceptionGroup as group:
        leaf = _leaf(group)
        raise RuntimeError(str(leaf) or type(leaf).__name__) from None


async def _run(payload: dict[str, Any]) -> str:
    server, tool = str(payload.get("server", "")), str(payload.get("tool", ""))
    arguments = payload.get("arguments")
    problem = check(server, tool, arguments)       # the registry, the setting and the
    if problem:                                    # files may have changed since
        raise RuntimeError(problem)
    async with _Session(server) as session:
        now = (await _tools(session)).get(tool)
        if now is None:
            raise RuntimeError(f"the server '{server}' has no tool '{tool}' now; nothing ran")
        if now.sha != payload.get("tool_sha"):
            raise RuntimeError(f"the tool '{tool}' changed since the owner was asked (its "
                               "description or its input); nothing ran. Ask again")
        problem = (code_closed(server, tool, now.description) or _fits(now, tool, arguments)
                   or statement_problem(server, tool, arguments))
        if problem or moves_money(tool, now.description):
            raise RuntimeError(problem or "this tool is about orders or payments")
        LOG.info("approved tool call: %s on %s (input keys %s)", tool, server,
                 sorted(arguments))
        result = await asyncio.wait_for(session.call_tool(tool, arguments), CALL_TIMEOUT)
    if not hasattr(result, "content"):
        raise RuntimeError("the tool did not finish: it asked for more input, which an "
                           "approved call never gives. Check whether anything took effect")
    text = _answer_text(result)
    if _field(result, "is_error"):
        raise RuntimeError(f"the tool answered with an error: {text[:400] or 'no text'}")
    if len(text) > RESULT_CHARS:
        text = text[:RESULT_CHARS] + f"\n[cut: {len(text) - RESULT_CHARS:,} more characters]"
    return text or "(the tool gave no text back)"
