"""One-time interactive setup wizard for the companion.

Run from the companion venv:  .venv\\Scripts\\python.exe -m agent.setup_wizard

Everything secret is typed at a getpass prompt (or, for Fred's Claude token, read off
this window's own screen) and goes straight into the Windows Credential Locker — never
into files, arguments, or chat. The wizard is the ONLY sanctioned way secrets enter the
system. The owner performs the account-side steps (BotFather, Google app password, X
developer portal) himself; the wizard just receives the resulting tokens.

Non-interactive flags:
    --quick         first setup from .env (setup.cmd runs this): checks the settings, prints
                    the link that binds the bot to you, and writes the guard's golden copies
    --verify        store/read/delete a dummy secret (Phase 0 verification gate)
    --power-audit   print the sleep/power posture report and exit
    --claude-token  give Fred its own long-lived Claude login (menu 8)
"""
from __future__ import annotations

import argparse
import contextlib
import ctypes
import datetime as dt
import getpass
import re
import secrets as pysecrets
import shutil
import sqlite3
import subprocess
import sys
import urllib.request
import json as _json
from collections.abc import Iterator
from ctypes import wintypes
from dataclasses import dataclass
from pathlib import Path
from typing import Any

# Allow running as a plain file from any cwd (python <path>\setup_wizard.py):
if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from agent.common import config as cfg_mod
from agent.common import paths, secrets_store
from agent.memory import db


def _detect_cli_path() -> str | None:
    """Find claude.exe, preferring the native install location."""
    native = str(Path.home() / ".local" / "bin" / "claude.exe")
    if Path(native).is_file():
        return native
    found = shutil.which("claude")
    return found


def do_cli_path() -> None:
    cfg = cfg_mod.load()
    detected = _detect_cli_path()
    print(f"Detected Claude CLI: {detected or 'NOT FOUND'}")
    entered = input("Press Enter to accept, or type an absolute path: ").strip()
    chosen = entered or detected
    if not chosen:
        print("No CLI path set — the brain cannot run without it.")
        return
    cfg.cli_path = chosen
    cfg_mod.save(cfg)
    print(f"Pinned cli_path = {chosen}")


def _bot_username(token: str) -> str | None:
    """Ask the Bot API for the bot's username (to print the deep link). Token never logged."""
    try:
        with urllib.request.urlopen(f"https://api.telegram.org/bot{token}/getMe", timeout=15) as r:
            data = _json.load(r)
        if data.get("ok"):
            return data["result"]["username"]
    except Exception:  # noqa: BLE001 - offline is fine; deep link printed later
        pass
    return None


def do_telegram(dev: bool = False) -> None:
    slot = secrets_store.TELEGRAM_DEV_BOT_TOKEN if dev else secrets_store.TELEGRAM_BOT_TOKEN
    print("\nCreate the bot yourself in Telegram: @BotFather -> /newbot -> name -> username ending in 'bot'.")
    print("Hardening: /setjoingroups -> Disable. Then paste the token below (input hidden).")
    token = getpass.getpass(f"{'DEV ' if dev else ''}Bot token: ").strip()
    if not token:
        print("Skipped.")
        return
    secrets_store.set_secret(slot, token)
    # Owner binding is NOT trust-on-first-use: generate a one-time secret; the agent
    # binds only to the /start that carries it.
    bind = pysecrets.token_urlsafe(16)
    secrets_store.set_secret(secrets_store.OWNER_BIND_SECRET, bind)
    username = _bot_username(token)
    print("\nToken stored in Credential Locker.")
    if username:
        print(f"OWNER BINDING: open this link (only you): https://t.me/{username}?start={bind}")
    else:
        print(f"OWNER BINDING: send your bot this exact message: /start {bind}")
    print("The agent binds to the first /start carrying this secret, then discards it.")


def do_gmail() -> None:
    print("\nGmail read-only access. You create the credential yourself:")
    print("  1) Ensure 2-Step Verification is ON for your Google account")
    print("  2) myaccount.google.com/apppasswords -> create app password named 'companion-agent'")
    pw = getpass.getpass("App password (16 chars, spaces ok, input hidden): ").replace(" ", "").strip()
    if not pw:
        print("Skipped.")
        return
    secrets_store.set_secret(secrets_store.GMAIL_APP_PASSWORD, pw)
    cfg = cfg_mod.load()
    cfg.mail_enabled = True
    cfg_mod.save(cfg)
    print("Stored. Mail sense enabled (read-only IMAP).")


def do_x() -> None:
    print("\nX posting (optional, PAID: pay-per-use credits; $0.015/post, $0.20 with a URL).")
    print("You provision everything yourself at console.x.com (Project -> App -> OAuth 1.0a keys),")
    print("and enable the 'Automated' label on the bot account. Paste the four keys (hidden):")
    vals = {}
    for label, slot in (
        ("API Key", secrets_store.X_API_KEY),
        ("API Key Secret", secrets_store.X_API_SECRET),
        ("Access Token", secrets_store.X_ACCESS_TOKEN),
        ("Access Token Secret", secrets_store.X_ACCESS_TOKEN_SECRET),
    ):
        v = getpass.getpass(f"{label}: ").strip()
        if not v:
            print("Incomplete — nothing stored.")
            return
        vals[slot] = v
    for slot, v in vals.items():
        secrets_store.set_secret(slot, v)
    print("Stored. X stays in dry-run until you also set x_enabled=true (ask the agent).")


def power_audit() -> str:
    """Report the machine's sleep posture — sleep is the #1 aliveness threat on a laptop."""
    lines = ["POWER POSTURE AUDIT", "=" * 40]
    for title, args in (
        ("Available sleep states", ["powercfg", "/a"]),
        ("Active scheme", ["powercfg", "/getactivescheme"]),
    ):
        try:
            out = subprocess.run(args, capture_output=True, text=True, timeout=20).stdout.strip()
        except (OSError, subprocess.TimeoutExpired) as e:
            out = f"(failed: {e})"
        lines += [f"\n--- {title}", out]
    lines += [
        "\nWhat matters for the companion:",
        " - Lid close / power button set to Sleep will take the agent offline until resume.",
        " - Option A: Settings > System > Power -> 'When plugged in, put my device to sleep' = Never,",
        "   and lid close (plugged in) = Do nothing. Agent stays alive on AC.",
        " - Option B: accept sleep gaps — the scheduler detects them and catches up on resume.",
        "Either is fine; the agent survives both. Choose deliberately.",
    ]
    return "\n".join(lines)


# ------------------------------------------------------------ Fred's own Claude token
# On 2026-11-01 `claude setup-token` printed the token in a Windows Terminal window that it
# retitled "claude" and that opened behind the browser; copying a 108-character token from
# there into a hidden prompt over TeamViewer was impractical. So the wizard reads the token
# off its own screen. The CLI also left the console's input mode at 0x0000 (typing
# invisible, Enter never ending a line), so the wizard puts the console back before it asks.
_TOKEN_RE = re.compile(r"sk-ant-[A-Za-z0-9_-]{40,}")
_ROW_START_RE = re.compile(r"sk-ant-[A-Za-z0-9_-]*")  # a wrapped token's first row can be short
_ROW_TAIL_RE = re.compile(r"[A-Za-z0-9_-]+")
# Bracketed-paste start/end markers; the ESC, or the ESC and the [, can arrive stripped.
# A token never contains "~", so removing these cannot cut into one.
_PASTE_MARK_RE = re.compile(r"\x1b?\[?20[01]~")
USUAL_TOKEN_LENGTH = 108  # sk-ant-oat01- plus 95 characters, as issued on 2026-11-01


def _tokens_on_screen(rows: list[str], width: int) -> set[str]:
    """Every distinct token on the screen, rejoining one that wrapped onto the next row(s).

    A token that runs to the right edge carries on at the start of the next row: that is
    how the console shows a line longer than the window is wide.
    """
    found: set[str] = set()
    for i, row in enumerate(rows):
        for m in _ROW_START_RE.finditer(row):
            token, end, j = m.group(0), m.end(), i
            while end == width and j + 1 < len(rows):
                j += 1
                tail = _ROW_TAIL_RE.match(rows[j])
                if not tail:
                    break
                token, end = token + tail.group(0), tail.end()
            if _TOKEN_RE.fullmatch(token):
                found.add(token)
    return found


def _token_in_paste(text: str) -> str | None:
    """The one token in a paste, whatever came with it: bracketed-paste markers, escape
    codes, quotes, an `export CLAUDE_CODE_OAUTH_TOKEN=` prefix. None unless exactly one."""
    found = set(_TOKEN_RE.findall(_PASTE_MARK_RE.sub(" ", text)))
    return found.pop() if len(found) == 1 else None


class _COORD(ctypes.Structure):
    _fields_ = [("X", wintypes.SHORT), ("Y", wintypes.SHORT)]


class _SMALL_RECT(ctypes.Structure):
    _fields_ = [("Left", wintypes.SHORT), ("Top", wintypes.SHORT),
                ("Right", wintypes.SHORT), ("Bottom", wintypes.SHORT)]


class _SCREEN_INFO(ctypes.Structure):  # CONSOLE_SCREEN_BUFFER_INFO
    _fields_ = [("dwSize", _COORD), ("dwCursorPosition", _COORD),
                ("wAttributes", wintypes.WORD), ("srWindow", _SMALL_RECT),
                ("dwMaximumWindowSize", _COORD)]


@dataclass
class _ConsoleState:
    input_mode: int | None
    output_mode: int | None
    title: str


class _Console:
    """The console window this wizard runs in, through kernel32.

    Opens CONIN$ and CONOUT$ itself, so it reaches the window even when stdin or stdout is
    redirected. Without a console (pythonw) every method quietly does nothing, and the
    wizard falls back to the hidden paste.
    """

    _VT_PROCESSING = 0x0004  # ENABLE_VIRTUAL_TERMINAL_PROCESSING

    def __init__(self) -> None:
        self._k32: Any = None

    def _kernel32(self) -> Any:
        if self._k32 is None:
            k32 = ctypes.WinDLL("kernel32", use_last_error=True)
            h, d = wintypes.HANDLE, wintypes.DWORD
            k32.CreateFileW.restype = h
            k32.CreateFileW.argtypes = [wintypes.LPCWSTR, d, d, wintypes.LPVOID, d, d, h]
            k32.CloseHandle.argtypes = [h]
            k32.GetConsoleMode.argtypes = [h, ctypes.POINTER(d)]
            k32.SetConsoleMode.argtypes = [h, d]
            k32.GetConsoleScreenBufferInfo.argtypes = [h, ctypes.POINTER(_SCREEN_INFO)]
            k32.ReadConsoleOutputCharacterW.argtypes = [h, wintypes.LPWSTR, d, _COORD,
                                                        ctypes.POINTER(d)]
            k32.WriteConsoleW.argtypes = [h, wintypes.LPCWSTR, d, ctypes.POINTER(d),
                                          wintypes.LPVOID]
            k32.FlushConsoleInputBuffer.argtypes = [h]
            k32.GetConsoleTitleW.argtypes = [wintypes.LPWSTR, d]
            k32.SetConsoleTitleW.argtypes = [wintypes.LPCWSTR]
            self._k32 = k32
        return self._k32

    @contextlib.contextmanager
    def _open(self, name: str) -> Iterator[int | None]:
        """CONIN$ (the keyboard) or CONOUT$ (the screen) of this console; None without one."""
        k32 = self._kernel32()
        # GENERIC_READ | GENERIC_WRITE, shared for read and write, OPEN_EXISTING
        handle = k32.CreateFileW(name, 0xC0000000, 3, None, 3, 0, None)
        if handle in (None, wintypes.HANDLE(-1).value):
            yield None
            return
        try:
            yield handle
        finally:
            k32.CloseHandle(handle)

    def _mode(self, name: str) -> int | None:
        mode = wintypes.DWORD()
        with self._open(name) as h:
            if h is None or not self._kernel32().GetConsoleMode(h, ctypes.byref(mode)):
                return None
        return mode.value

    def _set_mode(self, name: str, mode: int | None) -> None:
        with self._open(name) as h:
            if h is not None and mode is not None:
                self._kernel32().SetConsoleMode(h, mode)

    def save(self) -> _ConsoleState:
        """What the CLI may change: both console modes and the window title."""
        title = ctypes.create_unicode_buffer(1024)
        self._kernel32().GetConsoleTitleW(title, len(title))
        return _ConsoleState(self._mode("CONIN$"), self._mode("CONOUT$"), title.value)

    def restore(self, state: _ConsoleState) -> None:
        """Undo what the CLI leaves behind. Its input mode 0x0000 would make the next prompt
        hang: typing stays invisible and Enter never ends the line."""
        self._set_mode("CONIN$", state.input_mode)
        self._set_mode("CONOUT$", state.output_mode)
        self.write_vt("\x1b[?2004l\x1b[?25h")  # bracketed paste off, cursor visible

    def set_title(self, text: str) -> None:
        if text:
            self._kernel32().SetConsoleTitleW(text)

    def rows(self) -> tuple[list[str], int]:
        """The screen's text, top row down to the cursor or the window's bottom, and its width."""
        k32 = self._kernel32()
        info = _SCREEN_INFO()
        rows: list[str] = []
        with self._open("CONOUT$") as h:
            if h is None or not k32.GetConsoleScreenBufferInfo(h, ctypes.byref(info)):
                return [], 0
            width = info.dwSize.X
            buf = ctypes.create_unicode_buffer(width)
            got = wintypes.DWORD()
            for y in range(max(info.dwCursorPosition.Y, info.srWindow.Bottom) + 1):
                if not k32.ReadConsoleOutputCharacterW(h, buf, width, _COORD(0, y),
                                                       ctypes.byref(got)):
                    break
                rows.append(buf[:got.value].rstrip())
        return rows, width

    def write_vt(self, sequence: str) -> bool:
        """Send terminal control sequences; False when this console can't take them."""
        k32 = self._kernel32()
        if sys.stdout:
            sys.stdout.flush()  # what was printed before must land first
        mode = wintypes.DWORD()
        with self._open("CONOUT$") as h:
            if h is None or not k32.GetConsoleMode(h, ctypes.byref(mode)):
                return False
            if not k32.SetConsoleMode(h, mode.value | self._VT_PROCESSING):
                return False
            try:
                done = wintypes.DWORD()
                return bool(k32.WriteConsoleW(h, sequence, len(sequence), ctypes.byref(done),
                                              None))
            finally:
                k32.SetConsoleMode(h, mode.value)

    def clear(self) -> bool:
        """Clear the screen and the scrollback, so a token shown there is gone."""
        return self.write_vt("\x1b[H\x1b[2J\x1b[3J")

    def drop_typeahead(self) -> None:
        """Discard keys still waiting, such as the rest of a multi-line paste. getpass stops
        at the first line break; the rest would be typed into the shell once the wizard
        exits, and PowerShell keeps typed lines in its history file."""
        with self._open("CONIN$") as h:
            if h is not None:
                self._kernel32().FlushConsoleInputBuffer(h)


CONSOLE = _Console()


def _yes(prompt: str, *, default: bool) -> bool:
    answer = input(prompt).strip().lower()
    return default if not answer else answer in ("y", "yes")


def _confirm(token: str, found: str, *, ask: bool) -> bool:
    """Say how long the token is (never what it is); ask first when that matters."""
    if len(token) == USUAL_TOKEN_LENGTH:
        print(f"{found} ({len(token)} characters, the usual length).")
        return not ask or _yes("Store it for Fred? [Y/n] ", default=True)
    print(f"{found}, but it is {len(token)} characters long, not the usual "
          f"{USUAL_TOKEN_LENGTH}: a wrapped line or a doubled copy can do that.")
    return _yes("Store it anyway? [y/N] ", default=False)


def _token_from_screen(found: set[str]) -> str | None:
    """The one token on the screen, once you say yes; None unless there is exactly one."""
    if not found:
        print("I can't see a token on this window's screen. If it scrolled out of view,")
        print("scroll up to copy it.")
        return None
    if len(found) > 1:
        print(f"I can see {len(found)} different tokens on the screen, so I won't guess.")
        return None
    token = next(iter(found))
    if _confirm(token, "I can see one token on the screen", ask=True):
        return token
    print("Not storing that one; you can paste the token instead.")
    return None


def _token_from_paste(pasted: str) -> str | None:
    """The token in a hidden paste, picked out of whatever came with it."""
    if not pasted.strip():
        return None
    token = _token_in_paste(pasted)
    if token is None:
        print("That paste does not hold exactly one token (sk-ant-...).")
        return None
    return token if _confirm(token, "Got a token from the paste", ask=False) else None


def _record_token_date(when: dt.datetime | None = None) -> str:
    """Note in Fred's database when its token was stored. It runs out about a year later,
    and Fred sends one renewal reminder two weeks before (agent/core/auth_watch.py)."""
    stamp = (when or dt.datetime.now()).isoformat(timespec="seconds")
    conn = db.connect()
    try:
        with conn:
            conn.execute("INSERT INTO kv(key,value) VALUES(?,?) "
                         "ON CONFLICT(key) DO UPDATE SET value=?",
                         (secrets_store.CLAUDE_TOKEN_STORED_AT_KEY, stamp, stamp))
    finally:
        conn.close()
    return stamp


def _store_token(token: str) -> str:
    """Store the token, check that it reads back, and note the date for the reminder."""
    slot = secrets_store.CLAUDE_OAUTH_TOKEN
    try:
        secrets_store.set_secret(slot, token)
        same = secrets_store.get_secret(slot) == token
    except Exception as exc:  # noqa: BLE001 - name the type only: never risk echoing the token
        return f"Could not store it in the Credential Locker ({type(exc).__name__})."
    if not same:
        return ("The Credential Locker did not give the same token back, so Fred may not be "
                "able to log in. Run the wizard again.")
    report = [f"Stored in the Windows Credential Locker and read back ({len(token)} characters).",
              "Fred uses it from its next waking."]
    try:
        _record_token_date()
    except (sqlite3.Error, OSError) as exc:
        report.append(f"Could not note the date for Fred's renewal reminder "
                      f"({type(exc).__name__}: {exc}).")
    return "\n".join(report)


def do_claude_token() -> None:
    """Give Fred its OWN long-lived Claude login, so your interactive login can't break it.

    Runs `claude setup-token`: you approve in the browser and it prints a token in this
    window. The wizard reads the token off its own screen, asks you to confirm, stores it
    in the Credential Locker, checks that it reads back, then clears the screen and the
    scrollback. Without exactly one token on the screen it asks for a hidden paste instead.
    Only the token's length is ever printed, and it never goes into a file or a log. Fred
    reads it on its next waking; no restart needed.
    """
    cfg = cfg_mod.load()
    cli = cfg.cli_path or _detect_cli_path()
    if not cli:
        print("Claude CLI not found. Run option 1 first.")
        return
    print("Starting 'claude setup-token'. Approve in the browser window that opens, then come")
    print("back to this window: I read the token off the screen, so there is nothing to copy.")
    state = CONSOLE.save()
    try:
        subprocess.run([cli, "setup-token"], check=False)
    except OSError as exc:
        print(f"Could not start the Claude CLI ({type(exc).__name__}: {exc}).")
        return
    finally:
        CONSOLE.restore(state)
    CONSOLE.set_title("Fred setup: press Enter here")
    shown = False  # did a token reach the screen or the paste prompt? Then it must go.
    outcome = "Nothing was stored."
    try:
        found = _tokens_on_screen(*CONSOLE.rows())
        shown = bool(found)
        token = _token_from_screen(found)
        if token is None:
            pasted = getpass.getpass("Paste the token here, or press Enter to skip (input hidden): ")
            CONSOLE.drop_typeahead()
            shown = shown or bool(pasted.strip())
            token = _token_from_paste(pasted)
        if token is not None:
            outcome = _store_token(token)
    finally:
        CONSOLE.drop_typeahead()
        cleared = CONSOLE.clear() if shown else None
        CONSOLE.set_title(state.title)
    print(outcome)
    if cleared:
        print("Cleared the screen and the scrollback, so the token is no longer visible.")
    elif cleared is False:
        print("Could not clear the screen: close this window, the token may still be on it.")


def _model_connection() -> str:
    """Which model connection the Claude CLI will use, in words; '' when none is visible."""
    import os
    if os.environ.get("ANTHROPIC_BASE_URL"):
        if os.environ.get("ANTHROPIC_AUTH_TOKEN") or os.environ.get("ANTHROPIC_API_KEY"):
            return "the endpoint in ANTHROPIC_BASE_URL, with the key from .env"
        return ""
    if os.environ.get("ANTHROPIC_API_KEY"):
        return "the Anthropic API with ANTHROPIC_API_KEY"
    if os.environ.get("CLAUDE_CODE_OAUTH_TOKEN") or secrets_store.get_secret(
            secrets_store.CLAUDE_OAUTH_TOKEN):
        return "a Claude login token"
    if (Path.home() / ".claude" / ".credentials.json").is_file():
        return "your Claude Code login on this PC"
    return ""


def do_quick() -> int:
    """First setup from .env: settings check, owner-binding link, guard copies."""
    from agent.common import dotenv
    if not dotenv.load():
        print("No .env file. Copy .env.example to .env, fill it in, then run setup again.")
        return 1
    token = secrets_store.get_secret(secrets_store.TELEGRAM_BOT_TOKEN)
    if not token:
        print("TELEGRAM_BOT_TOKEN is empty in .env. Create a bot with @BotFather first.")
        return 1
    connection = _model_connection()
    if not connection:
        print("No model connection found. Set ANTHROPIC_API_KEY, or ANTHROPIC_BASE_URL with "
              "ANTHROPIC_AUTH_TOKEN, in .env, or log in once with `claude` (Claude Code).")
        return 1
    print(f"Model connection: {connection}.")
    cfg = cfg_mod.load()
    if cfg.authorized_user_id:
        print("The bot is already bound to its owner.")
    else:
        bind = pysecrets.token_urlsafe(16)
        secrets_store.set_secret(secrets_store.OWNER_BIND_SECRET, bind)
        username = _bot_username(token)
        if username:
            print(f"\nOWNER BINDING: open this link on your phone (only you): "
                  f"https://t.me/{username}?start={bind}")
        else:
            print(f"\nOWNER BINDING: send your bot this exact message: /start {bind}")
        print("Fred binds to the first /start that carries this secret, then forgets it.")
    sys.path.insert(0, str(paths.HOME / "tools"))
    import guard_update
    guard_update.main()
    print("\nSetup done. Start Fred with run.cmd, or run tools\\install_tasks.ps1 once to "
          "start him at every logon.")
    return 0


def do_verify() -> int:
    """Round-trip a dummy secret through the Credential Locker (Phase 0 gate)."""
    probe = "wizard-selftest"
    val = pysecrets.token_hex(8)
    secrets_store.set_secret(probe, val)
    got = secrets_store.get_secret(probe)
    deleted = secrets_store.delete_secret(probe)
    ok = got == val and deleted
    print(f"keyring backend: WinVaultKeyring pinned; round-trip {'OK' if ok else 'FAILED'}")
    return 0 if ok else 1


def main() -> int:
    ap = argparse.ArgumentParser(description="Companion setup wizard")
    ap.add_argument("--quick", action="store_true", help="first setup from .env")
    ap.add_argument("--verify", action="store_true")
    ap.add_argument("--power-audit", action="store_true")
    ap.add_argument("--claude-token", action="store_true",
                    help="give Fred its own long-lived Claude login")
    args = ap.parse_args()
    paths.ensure_dirs()

    if args.quick:
        return do_quick()
    if args.verify:
        return do_verify()
    if args.power_audit:
        print(power_audit())
        return 0

    if args.claude_token:
        do_claude_token()
        return 0

    actions = {
        "1": ("Pin Claude CLI path", do_cli_path),
        "2": ("Telegram bot token (+ owner-binding deep link)", do_telegram),
        "3": ("Telegram DEV bot token (for tests)", lambda: do_telegram(dev=True)),
        "4": ("Gmail app password (read-only IMAP)", do_gmail),
        "5": ("X API keys (optional, paid)", do_x),
        "6": ("Power/sleep audit", lambda: print(power_audit())),
        "7": ("Verify secret storage", do_verify),
        "8": ("Claude login token for Fred (long-lived, ~1 year)", do_claude_token),
    }
    while True:
        print("\n=== Companion setup ===")
        for k, (label, _) in actions.items():
            print(f"  [{k}] {label}")
        print("  [q] quit")
        choice = input("> ").strip().lower()
        if choice == "q":
            return 0
        if choice in actions:
            actions[choice][1]()


if __name__ == "__main__":
    sys.exit(main())
