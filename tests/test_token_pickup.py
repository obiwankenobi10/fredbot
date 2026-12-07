"""The wizard takes Fred's token off its own screen; Fred reminds the owner before it runs out.

Context: on 2026-11-01 `claude setup-token` printed Fred's new token in a Windows Terminal
window that the CLI retitled "claude" and that opened behind the browser. Copying a
108-character token from it into a hidden prompt over TeamViewer was impractical, and the
CLI left the console's input mode at 0x0000. A one-off helper read the token off that
screen instead; the wizard now does that itself. The token lasts about a year, so Fred
also sends one Telegram reminder two weeks before it runs out.

Fake tokens only. No test here touches a real terminal, the Credential Locker or Fred's
database: the console, the Locker and the database path are all replaced.
"""
from __future__ import annotations

import ast
import asyncio
import datetime as dt
import sys
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pytest

from agent.common import secrets_store
from agent.core import auth_watch as aw
from agent.memory import db as db_mod

ROOT = Path(__file__).resolve().parents[1]
RUNTIME_SRC = (ROOT / "agent" / "runtime.py").read_text(encoding="utf-8")
SLOT = secrets_store.CLAUDE_OAUTH_TOKEN
DATE_KEY = secrets_store.CLAUDE_TOKEN_STORED_AT_KEY


def fake(fill: str) -> str:
    """Token-shaped like the real thing: sk-ant-oat01- plus 95 characters."""
    return "sk-ant-oat01-" + (fill * 95)[:95]


TOKEN = fake("FAKEa")
OTHER = fake("FAKEb")


def screen(*lines: str, width: int = 120) -> tuple[list[str], int]:
    """Rows as the console holds them: wrapped at the window's width, right-stripped."""
    rows: list[str] = []
    for line in lines:
        while len(line) > width:
            rows.append(line[:width])
            line = line[width:]
        rows.append(line.rstrip())
    return rows, width


# ------------------------------------------------------------- reading the screen
def test_the_token_setup_token_prints_is_found():
    from agent.setup_wizard import _tokens_on_screen
    rows = screen("Long-lived authentication token created.", "", "Your OAuth token:", "",
                  TOKEN, "", "Store this token securely. You won't be able to see it again.")
    assert _tokens_on_screen(*rows) == {TOKEN}


@pytest.mark.parametrize("width", [80, 50, 30])
def test_a_token_wrapped_by_a_narrow_window_is_rejoined(width):
    from agent.setup_wizard import _tokens_on_screen
    assert _tokens_on_screen(*screen("Your OAuth token:", TOKEN, "Done.", width=width)) == {TOKEN}


def test_a_wrapped_token_that_starts_mid_row_is_rejoined():
    from agent.setup_wizard import _tokens_on_screen
    assert _tokens_on_screen(*screen("  Your OAuth token: " + TOKEN, width=80)) == {TOKEN}


def test_two_different_tokens_are_both_seen():
    """So the wizard can refuse to guess between them."""
    from agent.setup_wizard import _tokens_on_screen
    assert _tokens_on_screen(*screen(TOKEN, "", OTHER)) == {TOKEN, OTHER}


def test_the_same_token_twice_is_one_token():
    from agent.setup_wizard import _tokens_on_screen
    rows = screen(TOKEN, "", f"export CLAUDE_CODE_OAUTH_TOKEN={TOKEN}")
    assert _tokens_on_screen(*rows) == {TOKEN}


def test_naming_the_prefix_is_not_a_token():
    from agent.setup_wizard import _tokens_on_screen
    assert _tokens_on_screen(*screen("It usually starts with sk-ant-.", "sk-ant-oat01-x")) == set()


def test_a_token_at_the_edge_keeps_an_indented_next_row_out():
    from agent.setup_wizard import _tokens_on_screen
    rows = screen(TOKEN, "  Store this token securely.", width=len(TOKEN))
    assert _tokens_on_screen(*rows) == {TOKEN}


# ------------------------------------------------------------- the hidden paste
@pytest.mark.parametrize("pasted", [
    TOKEN,
    f"  {TOKEN}\t ",
    f"\x1b[200~{TOKEN}\x1b[201~",           # bracketed paste, as the terminal sends it
    f"[200~{TOKEN}[201~",                   # ... with the ESC lost on the way
    f"200~{TOKEN}201~",                     # ... and the [ too: "201" must not stick to it
    f"\x1b[32m{TOKEN}\x1b[0m",              # colour codes from a copied terminal line
    f'"{TOKEN}"',
    f"'{TOKEN}'",
    f"export CLAUDE_CODE_OAUTH_TOKEN={TOKEN}",
    f"export CLAUDE_CODE_OAUTH_TOKEN='{TOKEN}'",
    f'$env:CLAUDE_CODE_OAUTH_TOKEN = "{TOKEN}"',
    f"{TOKEN} {TOKEN}",                     # pasted twice
])
def test_the_token_is_picked_out_of_a_messy_paste(pasted):
    from agent.setup_wizard import _token_in_paste
    assert _token_in_paste(pasted) == TOKEN


@pytest.mark.parametrize("pasted", ["", "oops", "sk-ant-oat01-short", f"{TOKEN} {OTHER}"])
def test_a_paste_without_exactly_one_token_gives_none(pasted):
    from agent.setup_wizard import _token_in_paste
    assert _token_in_paste(pasted) is None


# ------------------------------------------------------------- the whole step
class FakeConsole:
    """The wizard's console window, stubbed: a screen to read and a log of what was done."""

    def __init__(self, *lines: str, width: int = 120, clears: bool = True) -> None:
        self.screen = screen(*lines, width=width)
        self.clears = clears
        self.done: list[str] = []

    def save(self):
        from agent.setup_wizard import _ConsoleState
        self.done.append("save")
        return _ConsoleState(0x1F7, 0x7, "Windows PowerShell")

    def restore(self, state) -> None:
        self.done.append("restore")

    def set_title(self, text: str) -> None:
        self.done.append(f"title {text}")

    def rows(self) -> tuple[list[str], int]:
        self.done.append("read")
        return self.screen

    def clear(self) -> bool:
        self.done.append("clear")
        return self.clears

    def drop_typeahead(self) -> None:
        self.done.append("drop")


@pytest.fixture()
def wizard(monkeypatch, tmp_path):
    """The token step with the CLI, the console, the Locker and the database replaced."""
    from agent import setup_wizard as w
    vault: dict[str, str] = {}
    monkeypatch.setattr(w.cfg_mod, "load", lambda: SimpleNamespace(cli_path="claude.exe"))
    monkeypatch.setattr(w.subprocess, "run", lambda args, **k: SimpleNamespace(returncode=0))
    monkeypatch.setattr(w.secrets_store, "set_secret", vault.__setitem__)
    monkeypatch.setattr(w.secrets_store, "get_secret", vault.get)
    monkeypatch.setattr(w.paths, "DB_FILE", tmp_path / "fred.sqlite")

    def run(console: FakeConsole, answers=(), paste: str | None = None) -> list[str]:
        """Run the step. answers feed input() in order (an exception is raised instead);
        paste feeds the hidden prompt, which must not appear when it is None."""
        asked: list[str] = []
        replies = list(answers)

        def fake_input(prompt: str = "") -> str:
            asked.append(prompt)
            reply = replies.pop(0)
            if isinstance(reply, BaseException):
                raise reply
            return reply

        def fake_getpass(prompt: str = "") -> str:
            asked.append(prompt)
            assert paste is not None, "asked for a paste"
            return paste

        monkeypatch.setattr(w, "CONSOLE", console)
        monkeypatch.setattr("builtins.input", fake_input)
        monkeypatch.setattr(w.getpass, "getpass", fake_getpass)
        w.do_claude_token()
        return asked

    return SimpleNamespace(w=w, vault=vault, run=run, db=tmp_path / "fred.sqlite")


def stored_at(db_path: Path) -> str | None:
    conn = db_mod.connect(db_path)
    try:
        row = conn.execute("SELECT value FROM kv WHERE key=?", (DATE_KEY,)).fetchone()
        return row[0] if row else None
    finally:
        conn.close()


PASTE_PROMPT = "Paste the token here, or press Enter to skip (input hidden): "


def test_the_token_on_screen_is_stored_after_one_enter(wizard, capsys):
    console = FakeConsole("Your OAuth token:", "", TOKEN)
    asked = wizard.run(console, answers=[""])
    assert wizard.vault == {SLOT: TOKEN}
    assert asked == ["Store it for Fred? [Y/n] "], "one Enter: nothing to copy or paste"
    out = capsys.readouterr().out
    assert "108 characters" in out and "read back" in out


def test_the_console_is_put_back_before_anything_is_asked(wizard):
    """The CLI leaves input mode 0x0000; a prompt asked before the restore would hang."""
    console = FakeConsole(TOKEN)
    wizard.run(console, answers=[""])
    assert console.done[:4] == ["save", "restore", "title Fred setup: press Enter here", "read"]


def test_the_screen_is_cleared_and_the_title_restored_at_the_end(wizard):
    console = FakeConsole(TOKEN)
    wizard.run(console, answers=[""])
    assert console.done[-2:] == ["clear", "title Windows PowerShell"]


def test_the_date_is_recorded_for_the_renewal_reminder(wizard):
    wizard.run(FakeConsole(TOKEN), answers=[""])
    stamp = stored_at(wizard.db)
    assert stamp is not None and len(stamp) == len("2026-11-01T00:28:40"), "local, to the second"
    assert abs((dt.datetime.now() - dt.datetime.fromisoformat(stamp)).total_seconds()) < 60


def test_the_token_is_never_printed(wizard, capsys):
    """Only its length, on every path: found, declined, pasted, glued, failed."""
    wizard.run(FakeConsole(TOKEN), answers=[""])
    wizard.run(FakeConsole(TOKEN), answers=["n"], paste="")
    wizard.run(FakeConsole(), paste=f"\x1b[200~{TOKEN}\x1b[201~")
    wizard.run(FakeConsole(TOKEN, "Store it.", width=len(TOKEN)), answers=[""], paste="")
    wizard.run(FakeConsole(TOKEN, OTHER), paste="oops")
    out = capsys.readouterr().out
    for secret in (TOKEN, OTHER):
        assert secret[13:45] not in out


def test_no_token_on_screen_falls_back_to_the_hidden_paste(wizard):
    asked = wizard.run(FakeConsole("Error: nothing here"), paste=f"\x1b[200~{TOKEN}\x1b[201~")
    assert wizard.vault == {SLOT: TOKEN}
    assert asked == [PASTE_PROMPT]


def test_two_tokens_on_screen_are_not_guessed_between(wizard):
    asked = wizard.run(FakeConsole(TOKEN, "", OTHER), paste=OTHER)
    assert asked == [PASTE_PROMPT], "never offer one of two"
    assert wizard.vault == {SLOT: OTHER}


def test_saying_no_offers_the_paste_instead(wizard):
    asked = wizard.run(FakeConsole(TOKEN), answers=["n"], paste=OTHER)
    assert asked == ["Store it for Fred? [Y/n] ", PASTE_PROMPT]
    assert wizard.vault == {SLOT: OTHER}


def test_a_token_glued_to_the_next_row_needs_an_explicit_yes(wizard):
    """A token ending exactly at the window's edge picks up the next row's first word.
    Its length gives it away, and then the default is No."""
    console = FakeConsole(TOKEN, "Store this token securely.", width=len(TOKEN))
    asked = wizard.run(console, answers=[""], paste="")
    assert asked[0] == "Store it anyway? [y/N] "
    assert wizard.vault == {}


def test_an_unusual_length_is_stored_on_an_explicit_yes(wizard):
    odd = "sk-ant-oat01-" + "x" * 50
    wizard.run(FakeConsole(), answers=["y"], paste=odd)
    assert wizard.vault == {SLOT: odd}


def test_a_token_that_was_shown_is_cleared_even_when_not_stored(wizard):
    console = FakeConsole(TOKEN)
    wizard.run(console, answers=["n"], paste="")
    assert wizard.vault == {} and "clear" in console.done


def test_a_failed_setup_token_leaves_its_message_readable(wizard):
    """No token on screen and none pasted: nothing to hide, so the CLI's error stays up."""
    console = FakeConsole("Error: OAuth flow cancelled")
    wizard.run(console, paste="")
    assert "clear" not in console.done and wizard.vault == {}


def test_leftover_paste_lines_are_dropped(wizard):
    """getpass stops at a paste's first line break; the rest must not reach the shell."""
    console = FakeConsole()
    wizard.run(console, paste=TOKEN)
    after_the_paste = console.done[console.done.index("read") + 1]
    assert after_the_paste == "drop", "dropped before any other prompt can read it"
    assert console.done[-3] == "drop", "and again on the way out"


def test_the_screen_is_cleared_even_on_ctrl_c(wizard):
    console = FakeConsole(TOKEN)
    with pytest.raises(KeyboardInterrupt):
        wizard.run(console, answers=[KeyboardInterrupt()])
    assert console.done[-2:] == ["clear", "title Windows PowerShell"]
    assert wizard.vault == {}


def test_a_locker_failure_is_reported_without_a_traceback(wizard, monkeypatch, capsys):
    def broken(name, value):
        raise OSError("vault unavailable")
    monkeypatch.setattr(wizard.w.secrets_store, "set_secret", broken)
    console = FakeConsole(TOKEN)
    wizard.run(console, answers=[""])
    out = capsys.readouterr().out
    assert "Could not store it in the Credential Locker (OSError)" in out
    assert "clear" in console.done
    assert stored_at(wizard.db) is None, "no date for a token that was never stored"


def test_a_read_back_mismatch_is_reported_and_dates_nothing(wizard, monkeypatch, capsys):
    monkeypatch.setattr(wizard.w.secrets_store, "get_secret", lambda name: "something else")
    wizard.run(FakeConsole(TOKEN), answers=[""])
    assert "did not give the same token back" in capsys.readouterr().out
    assert stored_at(wizard.db) is None


def test_a_cli_that_cannot_start_still_gets_the_console_back(wizard, monkeypatch, capsys):
    def missing(args, **k):
        raise FileNotFoundError(2, "The system cannot find the file specified")
    monkeypatch.setattr(wizard.w.subprocess, "run", missing)
    console = FakeConsole()
    assert wizard.run(console) == []
    assert console.done == ["save", "restore"]
    assert "Could not start the Claude CLI" in capsys.readouterr().out


# ------------------------------------------------------------- the renewal reminder
STORED = "2026-11-01T00:28:40"  # when the current token went into the Locker


class FakeTelegram:
    def __init__(self, deliver: bool = True) -> None:
        self.deliver = deliver
        self.sent: list[str] = []

    async def send(self, text: str) -> bool:
        if self.deliver:
            self.sent.append(text)
        return self.deliver


@pytest.fixture()
def conn(tmp_path, monkeypatch):
    monkeypatch.setattr(aw, "_has_own_token", lambda: True)
    c = db_mod.connect(tmp_path / "w.sqlite")
    c.execute("INSERT INTO kv(key,value) VALUES(?,?)", (DATE_KEY, STORED))
    c.commit()
    yield c
    c.close()


def remind(conn, tg: FakeTelegram, when: str) -> bool:
    """One daily run, by a fresh watcher each time, as after a restart."""
    watch = aw.AuthWatch(conn, tg.send)
    return asyncio.run(watch.remind_renewal(now=dt.datetime.fromisoformat(when)))


def test_the_current_token_is_due_on_2027_10_18():
    expires = dt.datetime.fromisoformat(STORED) + aw.TOKEN_LIFETIME
    assert expires.date() == dt.date(2027, 11, 1)
    assert (expires - aw.RENEWAL_LEAD).date() == dt.date(2027, 10, 18)


def test_nothing_is_sent_more_than_two_weeks_out(conn):
    tg = FakeTelegram()
    assert not remind(conn, tg, "2027-10-17T10:00:00")
    assert tg.sent == []


def test_one_reminder_two_weeks_before_naming_the_renewal_command(conn):
    tg = FakeTelegram()
    assert remind(conn, tg, "2027-10-18T10:00:00")
    assert len(tg.sent) == 1
    text = tg.sent[0]
    assert "--claude-token" in text and "in 14 days" in text and "2027-11-01" in text
    assert "won't help" in text, "claude /login is a dead end with the own token stored"


def test_only_one_reminder_per_token_even_across_restarts(conn):
    tg = FakeTelegram()
    for day in ("2027-10-18", "2027-10-19", "2027-10-25", "2027-10-31"):
        remind(conn, tg, f"{day}T10:00:00")
    assert len(tg.sent) == 1


def test_an_undelivered_reminder_is_retried_the_next_day(conn):
    tg = FakeTelegram(deliver=False)
    assert not remind(conn, tg, "2027-10-18T10:00:00")
    tg.deliver = True
    assert remind(conn, tg, "2027-10-19T10:00:00")
    assert len(tg.sent) == 1 and "in 13 days" in tg.sent[0]


def test_a_renewed_token_re_arms_the_reminder(conn):
    tg = FakeTelegram()
    remind(conn, tg, "2027-10-18T10:00:00")
    conn.execute("UPDATE kv SET value=? WHERE key=?", ("2027-10-20T09:00:00", DATE_KEY))
    conn.commit()
    assert not remind(conn, tg, "2027-10-21T10:00:00"), "the new token has a year to go"
    assert remind(conn, tg, "2028-10-06T10:00:00")
    assert len(tg.sent) == 2


def test_the_shared_login_gets_no_reminder(conn, monkeypatch):
    monkeypatch.setattr(aw, "_has_own_token", lambda: False)
    tg = FakeTelegram()
    assert not remind(conn, tg, "2027-10-25T10:00:00")
    assert tg.sent == []


def test_no_date_means_no_reminder_and_no_crash(conn):
    conn.execute("DELETE FROM kv WHERE key=?", (DATE_KEY,))
    conn.commit()
    assert not remind(conn, FakeTelegram(), "2027-10-25T10:00:00")


def test_an_unreadable_date_means_no_reminder_and_no_crash(conn):
    conn.execute("UPDATE kv SET value='last tuesday' WHERE key=?", (DATE_KEY,))
    conn.commit()
    assert not remind(conn, FakeTelegram(), "2027-10-25T10:00:00")


def test_a_date_with_a_time_zone_still_works(conn):
    conn.execute("UPDATE kv SET value=? WHERE key=?", ("2026-11-01T00:28:40+01:00", DATE_KEY))
    conn.commit()
    tg = FakeTelegram()
    assert remind(conn, tg, "2027-10-19T10:00:00")


def test_a_late_reminder_says_the_date_has_passed(conn):
    """Fred off for the whole two weeks: on its return it still says so, once."""
    tg = FakeTelegram()
    assert remind(conn, tg, "2027-11-03T10:00:00")
    assert "was due to run out around 2027-11-01" in tg.sent[0]


@pytest.mark.parametrize("when, phrase", [("2027-10-31T10:00:00", "tomorrow"),
                                          ("2027-11-01T00:10:00", "today")])
def test_the_last_days_are_named_plainly(when, phrase):
    expires = dt.datetime.fromisoformat(STORED) + aw.TOKEN_LIFETIME
    assert f"runs out {phrase}," in aw.renewal_text(expires, dt.datetime.fromisoformat(when))


def test_the_wizard_writes_the_date_the_watchdog_reads(wizard, monkeypatch):
    """The two halves meet in kv: store a token now, and the reminder comes ~351 days on."""
    wizard.run(FakeConsole(TOKEN), answers=[""])
    monkeypatch.setattr(aw, "_has_own_token", lambda: True)
    c = db_mod.connect(wizard.db)
    try:
        tg = FakeTelegram()
        watch = aw.AuthWatch(c, tg.send)
        assert not asyncio.run(watch.remind_renewal(now=dt.datetime.now() + dt.timedelta(days=340)))
        assert asyncio.run(watch.remind_renewal(now=dt.datetime.now() + dt.timedelta(days=355)))
    finally:
        c.close()


def test_the_reminder_runs_daily_on_the_existing_scheduler():
    """No new daemon: a daily job on Fred's own scheduler. LLM-free, so never yielded or
    paused away; it messages the owner, so it waits out quiet hours."""
    # Registered by agent/core/jobs.py; run with a fake scheduler in
    # tests/test_executors_and_jobs.py (its flags, and that the job calls the watcher).
    from types import SimpleNamespace

    from agent.common.config import CompanionConfig
    from agent.core.jobs import Jobs
    added: dict = {}
    scheduler = SimpleNamespace(
        add_daily=lambda name, hour, minute, fn, **flags: added.update({name: (fn, flags)}),
        add_interval=lambda name, seconds, fn, **flags: None)
    reminded: list = []

    async def remind() -> None:
        reminded.append(1)
    jobs = Jobs(brain=None, journal=None, cfg=CompanionConfig(), scheduler=scheduler,
                mail=None, gatherer=None, periodic=None, broker=None, send_to_owner=None,
                send_card=None, companion_server=None,
                login_watch=SimpleNamespace(remind_renewal=remind))
    jobs.register()
    job, flags = added["login-renewal"]
    assert flags["discretionary"] is False and flags["user_facing"] is True
    asyncio.run(job())
    assert reminded == [1]
    assert "login_watch=login_watch" in RUNTIME_SRC
    assert "brain.on_auth_change = login_watch" in RUNTIME_SRC, "one watcher, the loop's DB"
