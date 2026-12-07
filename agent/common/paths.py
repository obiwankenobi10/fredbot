"""Canonical filesystem paths for the companion.

Every module imports paths from here; nothing hardcodes a path. HOME is derived
from this file's own location so the companion is relocatable as a unit.
"""
from __future__ import annotations

import os
from pathlib import Path

HOME: Path = Path(__file__).resolve().parents[2]  # the folder this repository lives in
# WORK — the owner's work folder, set with FRED_WORK_ROOT (for example a projects folder).
# Read-only territory for the companion: it may inspect the owner's work (git history,
# reports, code) but never write there. Not set: Fred's own folder, so nothing outside it
# is readable until the owner names a folder. A scratch worktree that tests a proposed
# code change lives elsewhere, so it names the real tree with COMPANION_WORK_ROOT.
WORK_ROOT: Path = Path(os.environ.get("COMPANION_WORK_ROOT") or os.environ.get("FRED_WORK_ROOT")
                       or HOME).expanduser()
AGENT_DIR: Path = HOME / "agent"
IDENTITY_DIR: Path = HOME / "identity"
STATE_DIR: Path = HOME / "state"
LOGS_DIR: Path = HOME / "logs"
BACKUPS_DIR: Path = STATE_DIR / "backups"
SKILLS_DIR: Path = AGENT_DIR / "selfmod" / "skills"
SKILL_DRAFTS_DIR: Path = SKILLS_DIR / "drafts"
SKILLS_ACTIVE_DIR: Path = SKILLS_DIR / "active"
TASKS_DIR: Path = HOME / "tasks"  # Task Scheduler XML templates

CONFIG_FILE: Path = HOME / "config.json"
DB_FILE: Path = STATE_DIR / "companion.sqlite"
HEARTBEAT_FILE: Path = STATE_DIR / "heartbeat"
STATE_FILE: Path = STATE_DIR / "companion.state"  # stop contract: running|paused|stopped

# Identity blocks (working memory, re-injected each waking)
GENESIS_FILE: Path = IDENTITY_DIR / "GENESIS.md"  # [PROTECTED]
PERSONA_FILE: Path = IDENTITY_DIR / "PERSONA.md"
USER_MODEL_FILE: Path = IDENTITY_DIR / "USER_MODEL.md"
GOALS_FILE: Path = IDENTITY_DIR / "GOALS.md"
POLICY_FILE: Path = IDENTITY_DIR / "POLICY.md"

# Out-of-repo guard: golden copies + SHA-256 manifest of [PROTECTED] files.
# healthcheck.py verifies against this every 5 minutes; the agent must never write here.
# It lives in the home folder, NOT under %LOCALAPPDATA%: the Claude desktop app is a packaged
# Windows app and a process started from it gets a private copy of AppData, so a manifest
# written from a Claude session was invisible to the health checker (found 2026-11-29; the
# guard had verified nothing until then). The home folder is the same for every process.
LOCAL_APPDATA: Path = Path(os.environ.get("LOCALAPPDATA", str(Path.home() / "AppData" / "Local")))
# FRED_GUARD_DIR moves it (two copies of Fred on one PC need two guard folders).
GUARD_DIR: Path = Path(os.environ.get("FRED_GUARD_DIR") or Path.home() / "FredGuard")
GUARD_MANIFEST: Path = GUARD_DIR / "manifest.json"
GUARD_GOLDEN_DIR: Path = GUARD_DIR / "golden"

# Files the agent may never modify (enforced by bounded tools + guard verification).
PROTECTED_FILES: tuple[Path, ...] = (
    HOME / "supervisor.py",
    HOME / "healthcheck.py",
    AGENT_DIR / "core" / "approval.py",
    AGENT_DIR / "core" / "policy.py",
    GENESIS_FILE,
)


# Where Fred may WRITE. Deliberately far narrower than what it may read: its own
# workspace, the finds folder the owner reviews, and its report folder. Source code,
# config, secrets and the rest of the owner's files stay read-only — changing those
# is self-modification and goes through the Class B approval gate instead.
WORKSPACE_DIR: Path = HOME / "workspace"
# Finds Fred stages for the owner to review (actions/discovery.py), one .md file each.
FINDS_DIR: Path = HOME / "finds"
REPORTS_DIR: Path = HOME / "reports"

WRITABLE_ROOTS: tuple[Path, ...] = (WORKSPACE_DIR, FINDS_DIR, REPORTS_DIR)


def ensure_dirs() -> None:
    """Create all runtime directories that must exist before anything else runs."""
    for d in (IDENTITY_DIR, STATE_DIR, LOGS_DIR, BACKUPS_DIR, SKILL_DRAFTS_DIR,
              SKILLS_ACTIVE_DIR, TASKS_DIR, *WRITABLE_ROOTS):
        d.mkdir(parents=True, exist_ok=True)
