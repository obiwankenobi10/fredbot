"""Login watchdog: tell the owner when Fred's Claude login breaks, and when it comes back.

WHY: on 2026-09-27 at 23:36 the shared Claude login expired and Fred was unable to think
for ~47 hours — 52 consecutive failed wakings — and told nobody. brain.py knew exactly
what was wrong and even phrased the fix for the owner ("run 'claude /login' ... then I
recover on my own"), but wrote it only to the log. From outside, Fred simply looked dead.

The alert needs no model. Telegram does not depend on the Claude login, so this is the
one message Fred can always send even with its brain offline.

Rules, each for a reason:
  - Announce once per outage, not once per retry: the attention loop retries about
    hourly, which was 26 attempts on 09-28 alone.
  - Record when the outage STARTED immediately, but mark it ANNOUNCED only after a
    delivered send. Otherwise one failed send would silence the alert for the whole
    outage.
  - Announce recovery only if the breakage was announced — never tell the owner something
    is fixed that he was never told was broken.
  - State lives in the kv table, so a restart mid-outage neither re-alerts nor forgets.

Fred's own token (setup wizard option 8) runs out about a year after it was stored. So the
watchdog also speaks BEFORE the login breaks: one renewal reminder two weeks ahead, sent by
a daily job (remind_renewal), so the outage alert above need never fire.
"""
from __future__ import annotations

import datetime as dt
import sqlite3
import time
from collections.abc import Awaitable, Callable

from agent.common.logging_setup import get_logger

LOG = get_logger("companion.authwatch", "agent.log")

DOWN_SINCE_KEY = "auth_down_since"
ANNOUNCED_KEY = "auth_alert_sent"

DOWN_TEXT = """⚠️ I can't think right now — my Claude login has expired.

I'm still running, but I can't do anything useful until it's renewed.

Lasting fix (about a year): in the companion folder run
    .venv/Scripts/python.exe -m agent.setup_wizard --claude-token
then approve in the browser, come back to the wizard's window and press Enter: it reads
the token off the screen itself.

Quick fix (a few weeks): run  claude /login  in a terminal.

I'll keep trying every hour and message you as soon as I'm back."""

# With its own token stored, the CLI uses only that token and ignores the shared login, so
# the quick fix above cannot help. Name the one fix that will work.
OWN_TOKEN_DOWN_TEXT = """⚠️ I can't think right now — my own Claude login token has expired or been revoked.

I'm still running, but I can't do anything useful until it's renewed.

Fix: in the companion folder run
    .venv/Scripts/python.exe -m agent.setup_wizard --claude-token
then approve in the browser, come back to the wizard's window (it can sit behind the
browser) and press Enter: it reads the new token off the screen itself.

(claude /login doesn't help here: while my own token is stored, the CLI uses only that.)

I'll keep trying every hour and message you as soon as I'm back."""

# Fred's own token lasts about a year from when the wizard stored it (kv
# claude_token_stored_at). One reminder goes out two weeks before; it is keyed to that
# date, so storing a new token re-arms it.
TOKEN_LIFETIME = dt.timedelta(days=365)
RENEWAL_LEAD = dt.timedelta(days=14)
RENEWAL_SENT_KEY = "claude_token_renewal_sent"  # = the stored-at date it was sent for

RENEWAL_TEXT = """⏳ {head} After that I can't think until it's renewed.

To renew it, in the companion folder run
    .venv/Scripts/python.exe -m agent.setup_wizard --claude-token
then approve in the browser, come back to the wizard's window and press Enter. It reads
the new token off its own screen, so there is nothing to copy.

(claude /login won't help: while my own token is stored, the CLI uses only that.)"""


def renewal_text(expires: dt.datetime, now: dt.datetime) -> str:
    """The renewal reminder, counting the time left in calendar days."""
    left = (expires.date() - now.date()).days
    date = expires.date().isoformat()
    if left < 0:
        head = f"My own Claude login token was due to run out around {date}."
    else:
        when = {0: "today", 1: "tomorrow"}.get(left, f"in {left} days")
        head = f"My own Claude login token runs out {when}, around {date}."
    return RENEWAL_TEXT.format(head=head)


def _has_own_token() -> bool:
    """True when Fred thinks with its own token rather than the shared login."""
    from agent.common import secrets_store
    try:
        return bool(secrets_store.get_secret(secrets_store.CLAUDE_OAUTH_TOKEN))
    except Exception as exc:  # an unreadable Locker must not stop the alert
        LOG.warning("login watchdog: cannot read the Locker (%s)", type(exc).__name__)
        return False


def down_text() -> str:
    """The alert for the login Fred actually uses, naming only fixes that will work."""
    return OWN_TOKEN_DOWN_TEXT if _has_own_token() else DOWN_TEXT


def _duration(seconds: float) -> str:
    hours = seconds / 3600
    if hours < 1:
        return "less than an hour"
    if hours < 48:
        return f"about {hours:.0f} hours"
    return f"about {hours / 24:.1f} days"


class AuthWatch:
    """Edge-triggered login alerts. Call with down=True on an auth failure, False on success.
    remind_renewal() is the daily check ahead of the own token's expiry.

    Args:
        conn: sqlite connection owned by the CALLING thread (the event loop's journal).
        send: coroutine that delivers a message to the owner and returns True if delivered.
    """

    def __init__(self, conn: sqlite3.Connection,
                 send: Callable[[str], Awaitable[bool]]) -> None:
        self.conn = conn
        self.send = send

    def _get(self, key: str) -> str | None:
        row = self.conn.execute("SELECT value FROM kv WHERE key=?", (key,)).fetchone()
        return row[0] if row else None

    def _set(self, key: str, value: str) -> None:
        with self.conn:
            self.conn.execute("INSERT INTO kv(key,value) VALUES(?,?) "
                              "ON CONFLICT(key) DO UPDATE SET value=?", (key, value, value))

    def _clear(self) -> None:
        with self.conn:
            self.conn.execute("DELETE FROM kv WHERE key IN (?, ?)",
                              (DOWN_SINCE_KEY, ANNOUNCED_KEY))

    async def __call__(self, down: bool) -> None:
        since = self._get(DOWN_SINCE_KEY)
        if down:
            if since is None:
                self._set(DOWN_SINCE_KEY, str(time.time()))
                LOG.error("login watchdog: Claude login is DOWN — Fred cannot think")
            if self._get(ANNOUNCED_KEY) is None:
                if await self.send(down_text()):
                    self._set(ANNOUNCED_KEY, "1")
                    LOG.info("login watchdog: told the owner the login is down")
                else:
                    LOG.warning("login watchdog: alert NOT delivered — will retry next waking")
            return

        if since is None:
            return                          # healthy and was healthy: the common case
        announced = self._get(ANNOUNCED_KEY) is not None
        outage = _duration(time.time() - float(since))
        self._clear()
        LOG.info("login watchdog: login recovered after %s", outage)
        if announced:
            await self.send(f"✅ I'm back — my login works again. I was offline for {outage}.")

    async def remind_renewal(self, now: dt.datetime | None = None) -> bool:
        """Tell the owner once, two weeks ahead, that Fred's own token is about to run out.

        Marked sent only after a delivered send, like the outage alert, and keyed to the
        stored-at date, so the next token the wizard stores re-arms it. Returns True when
        the reminder went out.
        """
        from agent.common import secrets_store
        if not _has_own_token():
            return False                    # on the shared login there is nothing to renew
        stored = self._get(secrets_store.CLAUDE_TOKEN_STORED_AT_KEY)
        if stored is None:
            LOG.warning("login watchdog: no stored-at date for Fred's own token (kv %s) — "
                        "no renewal reminder until the wizard stores one",
                        secrets_store.CLAUDE_TOKEN_STORED_AT_KEY)
            return False
        if self._get(RENEWAL_SENT_KEY) == stored:
            return False                    # already told for this token
        try:
            stored_at = dt.datetime.fromisoformat(stored)
        except ValueError:
            LOG.warning("login watchdog: unreadable token date %r — no renewal reminder",
                        stored[:40])
            return False
        if stored_at.tzinfo is not None:    # the wizard writes local time without a zone
            stored_at = stored_at.astimezone().replace(tzinfo=None)
        expires = stored_at + TOKEN_LIFETIME
        now = now or dt.datetime.now()
        if now < expires - RENEWAL_LEAD:
            return False
        if not await self.send(renewal_text(expires, now)):
            LOG.warning("login watchdog: renewal reminder NOT delivered — will retry tomorrow")
            return False
        self._set(RENEWAL_SENT_KEY, stored)
        LOG.info("login watchdog: reminded the owner to renew Fred's own token (runs out ~%s)",
                 expires.date())
        return True
