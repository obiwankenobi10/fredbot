"""The token pickup in a REAL console: the wizard runs inside a 120x30 pseudoconsole.

test_token_pickup.py replaces the console. This file runs the wizard's own kernel32 code
in a pseudoconsole (ConPTY), the console behind Windows Terminal, where it failed on
2026-11-01, against a fake `claude setup-token` that does what the real one was seen
doing: retitle the window, leave input mode 0x0000, print the token. It checks that
the console comes back, the prompt answers, the token is stored and dated, and that
the clear really reaches the terminal (ESC[3J) with no token after it.

Fake token only. The child process stores into an in-memory keyring and a temporary
database: it cannot reach the real Credential Locker or Fred's own database.
"""
from __future__ import annotations

import ctypes
import json
import subprocess
import sys
import threading
import time
from ctypes import wintypes
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
TOKEN = "sk-ant-oat01-" + ("FAKEa" * 95)[:95]

pytestmark = pytest.mark.skipif(
    sys.platform != "win32" or not hasattr(ctypes.WinDLL("kernel32"), "CreatePseudoConsole"),
    reason="needs a Windows pseudoconsole")

FAKE_CLI = f'''
import ctypes, os, sys
from ctypes import wintypes
k32 = ctypes.WinDLL("kernel32")
k32.CreateFileW.restype = wintypes.HANDLE
k32.CreateFileW.argtypes = [wintypes.LPCWSTR, wintypes.DWORD, wintypes.DWORD, wintypes.LPVOID,
                            wintypes.DWORD, wintypes.DWORD, wintypes.HANDLE]
k32.SetConsoleMode.argtypes = [wintypes.HANDLE, wintypes.DWORD]
k32.SetConsoleTitleW("claude")
k32.SetConsoleMode(k32.CreateFileW("CONIN$", 0xC0000000, 3, None, 3, 0, None), 0)
sys.stdout.write("\\x1b[?2004h")
print("Long-lived authentication token created successfully!")
print()
print("Your OAuth token:")
print()
print("{TOKEN}")
print()
print("Store this token securely. You won't be able to see it again.")
if os.environ.get("FAKE_CLI_SCROLL"):
    for i in range(40):
        print("more output", i)
'''

CHILD = '''
import json, msvcrt, sys
from pathlib import Path
from types import SimpleNamespace
root, results, db_path, token = sys.argv[1], Path(sys.argv[2]), Path(sys.argv[3]), sys.argv[4]
sys.path.insert(0, root)
import keyring
from keyring.backend import KeyringBackend

class MemoryKeyring(KeyringBackend):
    priority = 1
    def __init__(self):
        super().__init__()
        self.items = {}
    def get_password(self, service, username):
        return self.items.get((service, username))
    def set_password(self, service, username, password):
        self.items[(service, username)] = password
    def delete_password(self, service, username):
        self.items.pop((service, username), None)

keyring.set_keyring(MemoryKeyring())
from agent.common import secrets_store
secrets_store._pinned = True            # never pin the real WinVault backend here
assert type(keyring.get_keyring()).__name__ == "MemoryKeyring"
from agent import setup_wizard as w
w.paths.DB_FILE = db_path
w.cfg_mod.load = lambda: SimpleNamespace(cli_path=sys.executable)   # runs ./setup-token
console = w.CONSOLE
before = console.save()
seen = {}
real_restore = console.restore
def restore(state):
    seen["mode_left_by_cli"] = console._mode("CONIN$")
    real_restore(state)
console.restore = restore
w.do_claude_token()
after = console.save()
stored = secrets_store.get_secret(secrets_store.CLAUDE_OAUTH_TOKEN) or ""
conn = w.db.connect(db_path)
dated = conn.execute("SELECT 1 FROM kv WHERE key=?",
                     (secrets_store.CLAUDE_TOKEN_STORED_AT_KEY,)).fetchone() is not None
conn.close()
results.write_text(json.dumps({
    "stored": stored == token, "dated": dated,
    "mode_before": before.input_mode, "mode_after": after.input_mode, **seen,
    "title_back": after.title == before.title,
    "token_on_screen": token[13:60] in "".join(console.rows()[0]),
    "keys_waiting": bool(msvcrt.kbhit()),
}), encoding="utf-8")
'''

_k32 = ctypes.WinDLL("kernel32", use_last_error=True)
_H, _D = wintypes.HANDLE, wintypes.DWORD


class _COORD(ctypes.Structure):
    _fields_ = [("X", wintypes.SHORT), ("Y", wintypes.SHORT)]


class _STARTUPINFOEXW(ctypes.Structure):
    _fields_ = [("cb", _D), ("lpReserved", wintypes.LPWSTR), ("lpDesktop", wintypes.LPWSTR),
                ("lpTitle", wintypes.LPWSTR), ("dwX", _D), ("dwY", _D), ("dwXSize", _D),
                ("dwYSize", _D), ("dwXCountChars", _D), ("dwYCountChars", _D),
                ("dwFillAttribute", _D), ("dwFlags", _D), ("wShowWindow", wintypes.WORD),
                ("cbReserved2", wintypes.WORD), ("lpReserved2", wintypes.LPVOID),
                ("hStdInput", _H), ("hStdOutput", _H), ("hStdError", _H),
                ("lpAttributeList", wintypes.LPVOID)]


class _PROCESS_INFORMATION(ctypes.Structure):
    _fields_ = [("hProcess", _H), ("hThread", _H), ("dwProcessId", _D), ("dwThreadId", _D)]


_k32.CreatePipe.argtypes = [ctypes.POINTER(_H), ctypes.POINTER(_H), wintypes.LPVOID, _D]
_k32.CreatePseudoConsole.argtypes = [_COORD, _H, _H, _D, ctypes.POINTER(_H)]
_k32.CreatePseudoConsole.restype = ctypes.c_long
_k32.ClosePseudoConsole.argtypes = [_H]
_k32.InitializeProcThreadAttributeList.argtypes = [wintypes.LPVOID, _D, _D,
                                                   ctypes.POINTER(ctypes.c_size_t)]
_k32.UpdateProcThreadAttribute.argtypes = [wintypes.LPVOID, _D, ctypes.c_size_t,
                                           wintypes.LPVOID, ctypes.c_size_t, wintypes.LPVOID,
                                           wintypes.LPVOID]
_k32.CreateProcessW.argtypes = [wintypes.LPCWSTR, wintypes.LPWSTR, wintypes.LPVOID,
                                wintypes.LPVOID, wintypes.BOOL, _D, wintypes.LPVOID,
                                wintypes.LPCWSTR, ctypes.POINTER(_STARTUPINFOEXW),
                                ctypes.POINTER(_PROCESS_INFORMATION)]
_k32.ReadFile.argtypes = [_H, wintypes.LPVOID, _D, ctypes.POINTER(_D), wintypes.LPVOID]
_k32.WriteFile.argtypes = [_H, wintypes.LPCVOID, _D, ctypes.POINTER(_D), wintypes.LPVOID]
_k32.WaitForSingleObject.argtypes = [_H, _D]
_k32.TerminateProcess.argtypes = [_H, wintypes.UINT]
_k32.CloseHandle.argtypes = [_H]
_k32.GetStdHandle.argtypes = [_D]
_k32.GetStdHandle.restype = _H
_k32.SetStdHandle.argtypes = [_D, _H]


def _run_in_pseudoconsole(argv: list[str], cwd: Path, steps: list[tuple[str, bytes]],
                          timeout: float = 45) -> str:
    """Run argv in a fresh 120x30 pseudoconsole; when each prompt text shows up, type the
    bytes. Returns everything the terminal side received."""
    in_r, in_w, out_r, out_w, hpc = _H(), _H(), _H(), _H(), _H()
    assert _k32.CreatePipe(ctypes.byref(in_r), ctypes.byref(in_w), None, 0)
    assert _k32.CreatePipe(ctypes.byref(out_r), ctypes.byref(out_w), None, 0)
    assert _k32.CreatePseudoConsole(_COORD(120, 30), in_r, out_w, 0, ctypes.byref(hpc)) == 0
    _k32.CloseHandle(in_r)
    _k32.CloseHandle(out_w)
    size = ctypes.c_size_t()
    _k32.InitializeProcThreadAttributeList(None, 1, 0, ctypes.byref(size))
    attrs = ctypes.create_string_buffer(size.value)
    assert _k32.InitializeProcThreadAttributeList(attrs, 1, 0, ctypes.byref(size))
    assert _k32.UpdateProcThreadAttribute(attrs, 0, 0x00020016,  # PSEUDOCONSOLE
                                          hpc.value, ctypes.sizeof(_H), None, None)
    si = _STARTUPINFOEXW(cb=ctypes.sizeof(_STARTUPINFOEXW),
                         lpAttributeList=ctypes.cast(attrs, wintypes.LPVOID))
    pi = _PROCESS_INFORMATION()
    # pytest's redirected std handles would leak into the console child instead of the
    # pseudoconsole's: blank them while it is created.
    std = (-10, -11, -12)
    saved = [_k32.GetStdHandle(i) for i in std]
    for i in std:
        _k32.SetStdHandle(i, None)
    try:
        assert _k32.CreateProcessW(None, ctypes.create_unicode_buffer(subprocess.list2cmdline(argv)),
                                   None, None, False, 0x00080000, None, str(cwd),
                                   ctypes.byref(si), ctypes.byref(pi))
    finally:
        for i, h in zip(std, saved):
            _k32.SetStdHandle(i, h)
    received = bytearray()
    lock = threading.Lock()

    def drain() -> None:
        buf, n = ctypes.create_string_buffer(65536), _D()
        while _k32.ReadFile(out_r, buf, len(buf), ctypes.byref(n), None) and n.value:
            with lock:
                received.extend(buf.raw[:n.value])

    def text() -> str:
        with lock:
            return received.decode("utf-8", "replace")

    reader = threading.Thread(target=drain, daemon=True)
    reader.start()
    deadline = time.monotonic() + timeout
    try:
        for prompt, keys in steps:
            while prompt not in text():
                assert time.monotonic() < deadline, f"the prompt {prompt!r} never appeared"
                assert _k32.WaitForSingleObject(pi.hProcess, 0) != 0, "the wizard exited early"
                time.sleep(0.05)
            time.sleep(0.2)
            _k32.WriteFile(in_w, keys, len(keys), ctypes.byref(_D()), None)
        left_ms = int(max(1.0, deadline - time.monotonic()) * 1000)
        if _k32.WaitForSingleObject(pi.hProcess, left_ms) != 0:
            _k32.TerminateProcess(pi.hProcess, 1)
            pytest.fail("the wizard never finished: a prompt hung")
    finally:
        time.sleep(0.2)
        _k32.ClosePseudoConsole(hpc)
        reader.join(5)
        for h in (in_w, out_r, _H(pi.hProcess), _H(pi.hThread)):
            _k32.CloseHandle(h)
    return text()


def _pickup(tmp_path: Path, monkeypatch, *, scrolled: bool, steps) -> tuple[dict, str]:
    cli_dir = tmp_path / "cli"
    cli_dir.mkdir()
    (cli_dir / "setup-token").write_text(FAKE_CLI, encoding="utf-8")
    child = tmp_path / "child.py"
    child.write_text(CHILD, encoding="utf-8")
    if scrolled:
        monkeypatch.setenv("FAKE_CLI_SCROLL", "1")
    results = tmp_path / "results.json"
    terminal = _run_in_pseudoconsole(
        [sys.executable, str(child), str(ROOT), str(results), str(tmp_path / "fred.sqlite"),
         TOKEN], cli_dir, steps)
    return json.loads(results.read_text(encoding="utf-8")), terminal


def _check(report: dict, terminal: str) -> None:
    assert report["mode_left_by_cli"] == 0, "the fake CLI should leave input mode 0x0000"
    assert report["mode_after"] == report["mode_before"], "input mode not restored"
    assert report["stored"] and report["dated"]
    assert report["title_back"]
    assert not report["token_on_screen"]
    assert "\x1b[3J" in terminal, "the scrollback clear never reached the terminal"
    assert TOKEN[13:60] not in terminal.rsplit("\x1b[3J", 1)[1]


def test_one_enter_stores_the_token_shown_in_a_real_console(tmp_path, monkeypatch):
    report, terminal = _pickup(tmp_path, monkeypatch, scrolled=False,
                               steps=[("[Y/n]", b"\r")])
    _check(report, terminal)


def test_a_token_scrolled_off_screen_is_pasted_and_the_rest_dropped(tmp_path, monkeypatch):
    """The token scrolled out of the 30-row screen: the wizard asks for a hidden paste.
    The paste's second line must not be left waiting for the shell."""
    report, terminal = _pickup(tmp_path, monkeypatch, scrolled=True,
                               steps=[("press Enter to skip",
                                       TOKEN.encode() + b"\rleftover line\r")])
    _check(report, terminal)
    assert not report["keys_waiting"]
