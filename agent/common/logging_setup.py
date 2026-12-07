"""Logging for a console-less (pythonw) resident process.

Rules enforced here:
- One rotating log file per writer process (shared rotating logs break on Windows: WinError 32).
- Every handler carries a secret-redaction filter (Telegram bot tokens live in Bot API URLs;
  a raised exception string would otherwise write the token to disk).
- sys.excepthook + asyncio exception handlers must be installed so a pythonw process can
  never die silently.
"""
from __future__ import annotations

import logging
import logging.handlers
import re
import sys
from pathlib import Path

from agent.common import paths

# Telegram bot token: "1234567890:AAxxxxxxxx..." — redact anywhere it appears.
# \d{8,} (no upper bound): a mistyped 18-digit id must still redact — a bounded
# quantifier can't match mid-digit-run (no word boundary inside digits).
_TG_TOKEN_RE = re.compile(r"\b\d{8,}:[A-Za-z0-9_-]{30,}\b")
# Generic long-secret heuristic for key=value style leaks in exception strings.
_KV_SECRET_RE = re.compile(r"(?i)\b(password|token|secret|api_key|apikey)\s*[=:]\s*\S+")


# Anthropic API keys and OAuth tokens ("sk-ant-api03-...", "sk-ant-oat01-...") are bare
# strings with no key= prefix, so neither pattern above would catch one.
_ANTHROPIC_RE = re.compile("sk-ant-[A-Za-z0-9_-]{16,}")


def _scrub(text: str) -> str:
    text = _TG_TOKEN_RE.sub("[REDACTED-TOKEN]", text)
    text = _ANTHROPIC_RE.sub("[REDACTED-ANTHROPIC]", text)
    return _KV_SECRET_RE.sub(lambda m: f"{m.group(1)}=[REDACTED]", text)


class RedactingFormatter(logging.Formatter):
    """Scrubs the FINAL formatted record — tracebacks included. A filter alone cannot
    do this: exception text is rendered by the formatter after filters run (this is
    exactly how an InvalidToken traceback once wrote a token to disk)."""

    def format(self, record: logging.LogRecord) -> str:
        try:
            return _scrub(super().format(record))
        except Exception:  # noqa: BLE001 - a broken formatter must never kill logging
            return super().format(record)


class SecretRedactionFilter(logging.Filter):
    """Redacts secret-shaped substrings from every record before it reaches disk."""

    def filter(self, record: logging.LogRecord) -> bool:
        try:
            msg = record.getMessage()
            redacted = _scrub(msg)
            if redacted != msg:
                record.msg = redacted
                record.args = ()
        except Exception:  # noqa: BLE001 - a broken filter must never kill logging
            pass
        return True


# One RotatingFileHandler per (process, filename). Many module loggers share the same
# file; giving each its own handler makes Windows rotation fail (WinError 32) because
# the other handlers hold the file open. Cache and share a single handler instead.
_HANDLERS: dict[str, logging.Handler] = {}


def _shared_handler(filename: str) -> logging.Handler:
    handler = _HANDLERS.get(filename)
    if handler is None:
        paths.LOGS_DIR.mkdir(parents=True, exist_ok=True)
        handler = logging.handlers.RotatingFileHandler(
            paths.LOGS_DIR / filename, maxBytes=2_000_000, backupCount=5, encoding="utf-8")
        handler.setFormatter(RedactingFormatter("%(asctime)s %(levelname)s %(name)s: %(message)s"))
        handler.addFilter(SecretRedactionFilter())
        _HANDLERS[filename] = handler
    return handler


def get_logger(name: str, filename: str, level: int = logging.INFO) -> logging.Logger:
    """Return a logger writing to logs/<filename> with rotation and redaction.

    All loggers pointing at the same filename share ONE handler instance (see above).

    Args:
        name: Logger name (dotted path convention).
        filename: Log file name inside the companion logs directory.
        level: Minimum level.
    """
    handler = _shared_handler(filename)
    logger = logging.getLogger(name)
    if handler not in logger.handlers:
        logger.addHandler(handler)
    logger.setLevel(level)
    logger.propagate = False
    return logger


def install_excepthook(logger: logging.Logger) -> None:
    """Route uncaught exceptions to the log — pythonw has no console to print to."""

    def _hook(exc_type: type[BaseException], exc: BaseException, tb: object) -> None:
        logger.critical("UNCAUGHT: %s", exc, exc_info=(exc_type, exc, tb))

    sys.excepthook = _hook


def log_file_path(filename: str) -> Path:
    """Absolute path of a log file (diagnostics helpers)."""
    return paths.LOGS_DIR / filename
