"""Fred's own long-lived Claude login.

Context: Fred borrowed the owner's interactive login (~/.claude/.credentials.json). Its refresh
token has a hard expiry; on 2026-10-27 it lapsed at 06:22, a CLI emptied the file at 08:10,
and Fred could not think for 4+ days (115 failed wakings) — the third outage from sharing
that login. `claude setup-token` issues a token that lasts about a year; Fred keeps it in the
Credential Locker and hands it to its CLI as CLAUDE_CODE_OAUTH_TOKEN.
"""
from __future__ import annotations

import inspect
import logging
import sys
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pytest

from agent.common import logging_setup, secrets_store
from agent.core import auth_watch, brain

FAKE = "sk-ant-oat01-TESTTESTTESTTESTTESTTEST"
# What the wizard accepts must look like the real thing: sk-ant-oat01- + 95 characters.
FAKE_FULL = "sk-ant-oat01-" + "TEST" * 23 + "TES"


# ------------------------------------------------------------------ the brain side
def test_no_token_means_no_change(monkeypatch):
    """Without a provisioned token Fred behaves exactly as before (shared login)."""
    monkeypatch.setattr(secrets_store, "get_secret", lambda name: None)
    assert brain._own_login() == {}


def test_a_stored_token_is_handed_to_the_cli(monkeypatch):
    monkeypatch.setattr(secrets_store, "get_secret",
                        lambda name: FAKE if name == secrets_store.CLAUDE_OAUTH_TOKEN else None)
    assert brain._own_login() == {"CLAUDE_CODE_OAUTH_TOKEN": FAKE}


def test_the_waking_actually_uses_it():
    """A helper can be perfectly tested and never called. Check the call site itself."""
    assert "**_own_login()" in inspect.getsource(brain._child_env), \
        "the token must reach the CLI's environment"
    # every CLI child Fred starts (run with a fake client in tests/test_brain_state.py:
    # test_freds_own_login_reaches_every_cli_child)
    for method in (brain.Brain._waking_locked, brain.Brain.review):
        assert "_child_env()" in inspect.getsource(method), method.__name__


def test_the_policy_gate_still_passes_with_the_token(monkeypatch):
    """The protected policy only polices the bypass variable; the token must not trip it."""
    from claude_agent_sdk import ClaudeAgentOptions
    from agent.core.policy import assert_waking_invariants
    monkeypatch.delenv("CLAUDE_CODE_BYPASS_ALL_PERMISSIONS", raising=False)
    async def gate(*_a, **_k):                  # Fred always attaches its gate
        return None
    opts = ClaudeAgentOptions(env={"CLAUDE_CODE_BYPASS_ALL_PERMISSIONS": "",
                                   "CLAUDE_CODE_OAUTH_TOKEN": FAKE},
                              permission_mode="default", setting_sources=[], tools=[],
                              can_use_tool=gate)
    assert_waking_invariants(opts)


# --------------------------------------------------------------- it never leaks
def test_a_bare_token_is_scrubbed_from_logs():
    assert FAKE not in logging_setup._scrub(f"env had {FAKE} in it")


def test_a_token_inside_a_traceback_is_scrubbed():
    """Exception text is rendered by the formatter, after filters run — scrub it there."""
    fmt = logging_setup.RedactingFormatter("%(message)s")
    try:
        raise RuntimeError(f"auth failed with {FAKE}")
    except RuntimeError:
        rec = logging.LogRecord("t", logging.ERROR, __file__, 1, "boom", None, sys.exc_info())
    out = fmt.format(rec)
    assert FAKE not in out and "[REDACTED-ANTHROPIC]" in out


# ---------------------------------------------------------------- the wizard
class NoTokenOnScreen:
    """The wizard's console, stubbed: a test must never read or clear a real terminal.
    An empty screen sends the wizard down the hidden-paste path."""

    def save(self):
        from agent.setup_wizard import _ConsoleState
        return _ConsoleState(None, None, "")

    def restore(self, state) -> None: ...
    def set_title(self, text: str) -> None: ...
    def rows(self): return [], 0
    def clear(self) -> bool: return True
    def drop_typeahead(self) -> None: ...


@pytest.fixture()
def wizard(monkeypatch, tmp_path):
    from agent import setup_wizard as w
    stored: dict[str, str] = {}
    ran: list[list[str]] = []
    monkeypatch.setattr(w.cfg_mod, "load", lambda: SimpleNamespace(cli_path="claude.exe"))
    monkeypatch.setattr(w.subprocess, "run", lambda args, **k: ran.append(args))
    monkeypatch.setattr(w.secrets_store, "set_secret", lambda n, v: stored.__setitem__(n, v))
    monkeypatch.setattr(w.secrets_store, "get_secret", stored.get)   # the read-back check
    monkeypatch.setattr(w, "CONSOLE", NoTokenOnScreen())
    monkeypatch.setattr(w.paths, "DB_FILE", tmp_path / "fred.sqlite")  # never Fred's own DB
    return w, stored, ran


def test_wizard_runs_setup_token_and_stores_the_paste(wizard, monkeypatch):
    w, stored, ran = wizard
    monkeypatch.setattr(w.getpass, "getpass", lambda prompt: FAKE_FULL)
    w.do_claude_token()
    assert ran == [["claude.exe", "setup-token"]], "list args, never a shell"
    assert stored == {secrets_store.CLAUDE_OAUTH_TOKEN: FAKE_FULL}


def test_wizard_refuses_something_that_is_not_a_token(wizard, monkeypatch):
    w, stored, _ = wizard
    monkeypatch.setattr(w.getpass, "getpass", lambda prompt: "oops")
    w.do_claude_token()
    assert stored == {}


def test_an_unexpected_format_needs_a_yes(wizard, monkeypatch):
    w, stored, _ = wizard
    monkeypatch.setattr(w.getpass, "getpass", lambda prompt: "sk-ant-oat01-" + "x" * 50)
    monkeypatch.setattr("builtins.input", lambda prompt="": "")
    w.do_claude_token()
    assert stored == {}, "unexpected length + no confirmation = nothing stored"


def test_the_flag_goes_straight_to_the_token_step(monkeypatch):
    from agent import setup_wizard as w
    called: list[bool] = []
    monkeypatch.setattr(w, "do_claude_token", lambda: called.append(True))
    monkeypatch.setattr(w.paths, "ensure_dirs", lambda: None)
    monkeypatch.setattr(sys, "argv", ["setup_wizard", "--claude-token"])
    assert w.main() == 0 and called == [True]


# --------------------------------------------------------------- the alert text
def test_the_alert_names_the_lasting_fix_and_the_quick_one():
    assert "--claude-token" in auth_watch.DOWN_TEXT
    assert "claude /login" in auth_watch.DOWN_TEXT


def test_the_alert_follows_the_login_in_use(monkeypatch):
    """Once Fred has its own token, 'claude /login' is a dead end; the alert must know."""
    monkeypatch.setattr(auth_watch, "_has_own_token", lambda: True)
    assert auth_watch.down_text() == auth_watch.OWN_TOKEN_DOWN_TEXT
    monkeypatch.setattr(auth_watch, "_has_own_token", lambda: False)
    assert auth_watch.down_text() == auth_watch.DOWN_TEXT


def _broken_locker(name):
    raise OSError("vault unavailable")


def test_a_locker_error_still_lets_the_alert_out(monkeypatch):
    monkeypatch.setattr(secrets_store, "get_secret", _broken_locker)
    assert auth_watch.down_text() == auth_watch.DOWN_TEXT


def test_an_unreadable_locker_falls_back_to_the_shared_login(monkeypatch):
    """A Locker error must not crash every waking; the shared login is the fallback."""
    monkeypatch.setattr(secrets_store, "get_secret", _broken_locker)
    assert brain._own_login() == {}


def test_the_auth_error_names_the_fix_for_the_login_in_use():
    # Run, not read: tests/test_brain_state.py::test_a_failed_login_is_reported_and_names_the_fix
    src = inspect.getsource(brain.Brain._waking_locked)
    assert 'env.get("CLAUDE_CODE_OAUTH_TOKEN")' in src
