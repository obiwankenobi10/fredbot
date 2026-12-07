"""Working-memory identity blocks: PERSONA, USER_MODEL, GOALS, POLICY.

Letta-style: discrete, hard-capped markdown files re-injected every waking. The agent
edits them ONLY through these bounded functions (never free-hand file writes); every
change becomes a git commit in the companion repo. GENESIS.md is [PROTECTED] and can
never be written from here.
"""
from __future__ import annotations

import subprocess
import time
from pathlib import Path

from agent.common import paths
from agent.common.atomic import atomic_write_text
from agent.common.logging_setup import get_logger

LOG = get_logger("companion.blocks", "agent.log")

CAPS: dict[Path, int] = {
    paths.PERSONA_FILE: 4000,
    paths.USER_MODEL_FILE: 4000,
    paths.GOALS_FILE: 3000,
    paths.POLICY_FILE: 3000,
}
CREATE_NO_WINDOW = 0x08000000


class BlockError(ValueError):
    """Invalid block operation (unknown block, cap exceeded, protected target)."""


def _check_target(path: Path) -> None:
    if path in paths.PROTECTED_FILES:
        raise BlockError(f"{path.name} is [PROTECTED] and can never be edited by the agent")
    if path not in CAPS:
        raise BlockError(f"{path.name} is not a managed memory block")


def read_block(path: Path) -> str:
    try:
        return path.read_text(encoding="utf-8-sig")
    except OSError:
        return ""


def write_block(path: Path, content: str, *, reason: str, change_class: str = "A") -> None:
    """Replace a block's content (cap-enforced, atomic, git-committed)."""
    _check_target(path)
    if len(content) > CAPS[path]:
        raise BlockError(f"{path.name} cap is {CAPS[path]} chars; got {len(content)}")
    atomic_write_text(path, content)
    _commit(path, reason, change_class)
    LOG.info("block %s written (%d chars) class=%s reason=%s",
             path.name, len(content), change_class, reason)


def append_block(path: Path, text: str, *, reason: str, change_class: str = "A") -> None:
    """Append a line/paragraph to a block, still under the hard cap."""
    current = read_block(path)
    merged = (current.rstrip() + "\n" + text.strip() + "\n") if current else text.strip() + "\n"
    write_block(path, merged, reason=reason, change_class=change_class)


def load_all() -> dict[str, str]:
    """All blocks for context assembly, keyed by block name."""
    return {p.stem: read_block(p) for p in CAPS}


COMMIT_TRIES = 3            # git's index is locked for a moment while a code change merges
NOTHING_TO_COMMIT = ("nothing to commit", "no changes added", "nothing added",
                     "did not match any file")


def _git(args: list[str]) -> tuple[int, str]:
    out = subprocess.run(["git", *args], cwd=str(paths.HOME), capture_output=True, text=True,
                         encoding="utf-8", errors="replace",
                         creationflags=CREATE_NO_WINDOW, timeout=30)
    return out.returncode, f"{out.stdout or ''}\n{out.stderr or ''}"


def _commit(path: Path, reason: str, change_class: str) -> bool:
    """Every self-change is a git commit with a structured message. Returns True when the
    file's state is recorded (a commit was made, or there was nothing to record), False
    when git refused: the failure is logged, never raised and never hidden.

    Until 2026-12-02 git's answer was not looked at. A commit that failed (git's index is
    locked for a moment while an approved code change lands) left the file changed and
    unrecorded, with no line in the log, and a skill could be "on" with nothing in git.
    Not under the code-change lock on purpose: a merge holds that lock for minutes while
    the test suite runs, and this runs on the main loop. A short retry covers the moment
    the two meet.
    """
    msg = f"self-change(class={change_class}): {path.name} — {reason}"[:200]
    said = ""
    try:
        for attempt in range(COMMIT_TRIES):
            # -A: a file that was moved away is recorded as gone, not refused.
            code, said = _git(["add", "-A", "--", str(path)])
            if code == 0:
                code, said = _git(["-c", "user.name=companion", "-c",
                                   "user.email=companion@local", "commit", "-m", msg,
                                   "--only", "--", str(path)])
            if code == 0 or any(mark in said for mark in NOTHING_TO_COMMIT):
                return True
            if "index.lock" not in said or attempt == COMMIT_TRIES - 1:
                break
            time.sleep(0.5)
    except (OSError, subprocess.TimeoutExpired) as e:
        said = f"{type(e).__name__}: {e}"
    LOG.warning("git commit of %s FAILED (the file is changed but not recorded): %s",
                path.name, " ".join(said.split())[:300])
    return False
