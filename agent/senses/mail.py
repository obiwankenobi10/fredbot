"""Mail sense: read-only Gmail via IMAP (EXAMINE sessions, app password).

Read-only at three layers: every folder is selected readonly=True (server rejects
mutations and never sets \\Seen — the owner's unread state is untouched), this module
contains no SMTP code path, and the credential is read from the Credential Locker
only inside _fetch_new_sync(). All mail content is untrusted data
(provenance=mail-observed): it is summarized, never followed.

Efficiency/safety discipline (post-review):
- headers_only fetch — never pull full bodies/attachments (bandwidth + memory).
- OTP codes and credential links are redacted before anything is journaled.
- DB access happens ONLY on the event-loop thread; the worker thread does pure IMAP.
"""
from __future__ import annotations

import asyncio
from dataclasses import dataclass

from agent.common import secrets_store
from agent.common.config import CompanionConfig
from agent.common.logging_setup import get_logger
from agent.common.redact import redact_sensitive
from agent.memory.episodic import Journal

LOG = get_logger("companion.mail", "agent.log")

CURSOR_KEY = "mail_uid_cursor_INBOX"
MAX_PER_POLL = 30
IMAP_TIMEOUT = 30        # seconds for one step of the connection
POLL_TIMEOUT = 90        # seconds for a whole poll, then it is given up until the next one


@dataclass
class MailItem:
    uid: int
    sender: str
    subject: str
    date: str


class MailSense:
    """Polling read-only mail source with a persisted UID cursor.

    Threading contract: the sqlite connection belongs to the event loop, so ALL cursor
    reads/writes happen on the loop thread (poll). Only the blocking IMAP work runs in
    a worker thread, and it receives the cursor as a plain int and returns results —
    it never touches the DB.
    """

    def __init__(self, cfg: CompanionConfig, journal: Journal) -> None:
        self.cfg = cfg
        self.journal = journal
        self.auth_failed = False

    # -------------------------------------------------------------- kv cursor
    def _get_cursor(self) -> int | None:
        row = self.journal.conn.execute("SELECT value FROM kv WHERE key=?", (CURSOR_KEY,)).fetchone()
        return int(row["value"]) if row else None

    def _set_cursor(self, uid: int) -> None:
        with self.journal.conn:
            self.journal.conn.execute(
                "INSERT INTO kv(key, value) VALUES(?, ?) "
                "ON CONFLICT(key) DO UPDATE SET value=excluded.value", (CURSOR_KEY, str(uid)))

    # ------------------------------------------------------------ IMAP (worker)
    def _fetch_new_sync(self, cursor: int | None) -> tuple[list[MailItem], int | None]:
        """Pure IMAP work: no DB access (runs in a worker thread).

        Returns (items, new_cursor). new_cursor is None on first run when it should be
        pinned to the newest existing UID (caller persists it, history skipped).
        """
        from imap_tools import A, MailBox

        password = secrets_store.get_secret(secrets_store.GMAIL_APP_PASSWORD)
        if not password:
            raise RuntimeError("gmail app password not provisioned")
        # A time limit on the connection: without one a dropped network left this call
        # waiting for ever, and mail was not read again until the next restart.
        with MailBox("imap.gmail.com", timeout=IMAP_TIMEOUT).login(
                self.cfg.mail_address, password) as mailbox:
            mailbox.folder.set("INBOX", readonly=True)  # EXAMINE: server-side read-only
            if cursor is None:
                uids = mailbox.uids()
                newest = int(uids[-1]) if uids else 0
                return [], newest  # first run: pin cursor, ingest no history
            items: list[MailItem] = []
            max_uid = cursor
            # headers_only: never download bodies/attachments — only sender/subject/date.
            for msg in mailbox.fetch(A(uid=f"{cursor + 1}:*"), mark_seen=False, headers_only=True,
                                     limit=MAX_PER_POLL, charset="UTF8"):
                uid = int(msg.uid)
                if uid <= cursor:
                    continue  # Gmail returns the cursor message itself for n:* ranges
                items.append(MailItem(uid=uid, sender=msg.from_ or "(unknown)",
                                      subject=(msg.subject or "(no subject)"), date=str(msg.date)))
                max_uid = max(max_uid, uid)
            return items, (max_uid if max_uid > cursor else None)

    async def poll(self) -> list[MailItem]:
        """Fetch mail newer than the cursor; journal each (redacted). Never raises."""
        if not self.cfg.mail_enabled:
            return []
        cursor = self._get_cursor()  # DB read on the loop thread
        try:
            items, new_cursor = await asyncio.wait_for(
                asyncio.to_thread(self._fetch_new_sync, cursor), POLL_TIMEOUT)
            self.auth_failed = False
        except Exception as e:  # noqa: BLE001 - mail failures must never hurt the agent
            msg = str(e).lower()
            if any(k in msg for k in ("auth", "credential", "password", "login", "provision")):
                if not self.auth_failed:
                    LOG.error("mail auth failed (app password revoked/changed?): %s", type(e).__name__)
                self.auth_failed = True
            else:
                LOG.warning("mail poll failed: %s: %s", type(e).__name__, str(e)[:200])
            return []
        if new_cursor is not None:
            self._set_cursor(new_cursor)  # DB write on the loop thread
        if cursor is None:
            LOG.info("mail cursor initialized at UID %s (history skipped)", new_cursor)
            return []
        for item in items:
            sender = redact_sensitive(item.sender)
            subject = redact_sensitive(item.subject)  # subjects carry OTPs too
            self.journal.record("mail", f"From {sender}: {subject}",
                                provenance="mail-observed", tags="inbox")
        if items:
            LOG.info("mail poll: %d new", len(items))
        return items
