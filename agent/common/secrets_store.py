"""Secret storage: the .env file first, then Windows Credential Locker (DPAPI, per-Windows-user).

A secret in .env (see agent/common/dotenv.py) wins; it is kept inside this process and never
put into the environment of the programs Fred starts. Without one, the Credential Locker
entry written by the setup wizard is used.

The keyring backend is pinned explicitly: entry-point discovery is both slower and
breaks under PyInstaller freezing ("NoKeyringError"). Secrets flow user -> getpass
prompt -> Credential Locker -> the single consuming class; they must never appear in
config files, logs, environment variables, or LLM context.
"""
from __future__ import annotations

import keyring
from keyring.backends.Windows import WinVaultKeyring

SERVICE = "fred"

# Known secret slots (usernames within the service).
TELEGRAM_BOT_TOKEN = "telegram-bot-token"
TELEGRAM_DEV_BOT_TOKEN = "telegram-dev-bot-token"
GMAIL_APP_PASSWORD = "gmail-app-password"  # betterleaks:allow (a slot name, not a password)
X_API_KEY = "x-api-key"
X_API_SECRET = "x-api-secret"
X_ACCESS_TOKEN = "x-access-token"
X_ACCESS_TOKEN_SECRET = "x-access-token-secret"
OWNER_BIND_SECRET = "owner-bind-secret"  # one-time deep-link binding secret, cleared after bind

# Fred's OWN long-lived Claude login, from `claude setup-token` (lasts about a year).
# Without it Fred borrows the interactive login in ~/.claude/.credentials.json, whose
# refresh token has a hard expiry: it lapsed 2026-10-27 06:22, a CLI emptied the file at
# 08:10, and Fred could not think for 4+ days (115 failed wakings) — the third outage
# caused by sharing that login. Passed to the CLI as CLAUDE_CODE_OAUTH_TOKEN; never logged.
CLAUDE_OAUTH_TOKEN = "claude-oauth-token"
# When that token was stored, as local ISO time ("2026-11-01T00:28:40"). Not a secret, so
# it lives in the kv table of Fred's database, not here: the setup wizard writes it, and
# auth_watch reminds the owner to renew two weeks before the token's year runs out.
CLAUDE_TOKEN_STORED_AT_KEY = "claude_token_stored_at"

_pinned = False


def _pin_backend() -> None:
    global _pinned
    if not _pinned:
        keyring.set_keyring(WinVaultKeyring())
        _pinned = True


def get_secret(name: str) -> str | None:
    """Read a secret; returns None if not provisioned."""
    from agent.common import dotenv
    from_env = dotenv.secret(name.upper().replace("-", "_"))
    if from_env:
        return from_env
    _pin_backend()
    return keyring.get_password(SERVICE, name)


def set_secret(name: str, value: str) -> None:
    """Store a secret (overwrites)."""
    _pin_backend()
    keyring.set_password(SERVICE, name, value)


def delete_secret(name: str) -> bool:
    """Delete a secret. Returns True if it existed."""
    _pin_backend()
    try:
        keyring.delete_password(SERVICE, name)
        return True
    except keyring.errors.PasswordDeleteError:
        return False
