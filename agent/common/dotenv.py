"""Settings from the .env file in Fred's folder (see .env.example).

Two kinds of lines, kept apart on purpose:

- Secrets Fred itself uses (the Telegram bot token, the mail password, the X keys) stay in
  this module and are handed out only through ``secrets_store.get_secret``. They never go
  into the process environment, so the Claude CLI and the MCP servers it starts never see
  them.
- Everything else (the model connection such as ANTHROPIC_BASE_URL, ANTHROPIC_AUTH_TOKEN or
  ANTHROPIC_API_KEY, and Fred's own FRED_* settings) goes into the process environment,
  because the Claude CLI that Fred starts reads its model connection from there. A value in
  .env wins over one inherited from the shell, so .env is the one place to look.

Only ``KEY=value`` lines are read; ``#`` starts a comment line; quotes around a value are
removed. Nothing is ever logged.
"""
from __future__ import annotations

import os
from pathlib import Path

from agent.common import paths

ENV_FILE: Path = paths.HOME / ".env"

SECRET_KEYS: frozenset[str] = frozenset({
    "TELEGRAM_BOT_TOKEN", "TELEGRAM_DEV_BOT_TOKEN", "GMAIL_APP_PASSWORD",
    "X_API_KEY", "X_API_SECRET", "X_ACCESS_TOKEN", "X_ACCESS_TOKEN_SECRET", "X_BEARER_TOKEN",
    "CLAUDE_OAUTH_TOKEN"})

_secrets: dict[str, str] = {}
_loaded_from: Path | None = None


def parse(text: str) -> dict[str, str]:
    """KEY=value pairs of a .env text."""
    values: dict[str, str] = {}
    for raw in text.splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        if line.lower().startswith("export "):
            line = line[7:].lstrip()
        key, _, value = line.partition("=")
        key, value = key.strip(), value.strip()
        if len(value) >= 2 and value[0] == value[-1] and value[0] in "\"'":
            value = value[1:-1]
        if key.replace("_", "").isalnum():
            values[key] = value
    return values


def load(path: Path | None = None) -> bool:
    """Read the .env file once. Returns True when a file was read."""
    global _loaded_from
    target = path or ENV_FILE
    if _loaded_from == target:
        return True
    try:
        text = target.read_text(encoding="utf-8-sig")
    except OSError:
        return False
    for key, value in parse(text).items():
        if key in SECRET_KEYS:
            if value:
                _secrets[key] = value
        else:
            os.environ[key] = value
    _loaded_from = target
    return True


def secret(key: str) -> str | None:
    """A secret from .env (loaded on first use), or None."""
    load()
    return _secrets.get(key) or None
