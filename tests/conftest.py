"""Test isolation: the suite must never write into Fred's production log.

It used to. On 2026-09-29 a test run wrote "login watchdog: Claude login is DOWN — Fred
cannot think" and a "telegram is on fire" traceback into logs/agent.log, seconds before
that same file was read to decide whether Fred was actually dead. A fake outage in the
production log is worse than no log: it is exactly the signal a diagnosis relies on.

Every logger's file handler resolves paths.LOGS_DIR when it is first created, and agent
modules create theirs at import time. pytest loads this file before any test module, so
redirecting the attribute here reaches every handler in the suite.
"""
from __future__ import annotations

import os
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

# The suite routes among a fixed set of MCP server names (tests/fixtures/mcp_servers.json),
# never the servers installed on the PC that runs it. Set before any agent module is imported.
os.environ["FRED_MCP_CONFIG"] = str(Path(__file__).resolve().parent / "fixtures" / "mcp_servers.json")

from agent.common import paths  # noqa: E402 - must run before any logger is created

PRODUCTION_LOGS_DIR = paths.LOGS_DIR
paths.LOGS_DIR = Path(tempfile.mkdtemp(prefix="companion-test-logs-"))

# The same for the note "a waking has held the mark" (agent/core/taint.py): many tests set
# the mark, and Fred's live state folder must not learn of it.
from agent.core import taint  # noqa: E402

taint.EVER_FILE = Path(tempfile.mkdtemp(prefix="companion-test-state-")) / "private_written"
