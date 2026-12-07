"""Process lifecycle: stop contract, heartbeat, single-instance mutex.

The stop contract is one file (state/companion.state) holding running|paused|stopped,
honored by supervisor, healthcheck AND the agent — so an intentional stop is never
fought by a watchdog.
"""
from __future__ import annotations

import ctypes
import time
from ctypes import wintypes
from enum import StrEnum

from agent.common import paths
from agent.common.atomic import atomic_write_text

ERROR_ALREADY_EXISTS = 183
# Declared in full, as in supervisor.py (2026-12-02): the error of the call itself, and
# handles at their full 64 bits.
_kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
_kernel32.CreateMutexW.argtypes = (wintypes.LPVOID, wintypes.BOOL, wintypes.LPCWSTR)
_kernel32.CreateMutexW.restype = wintypes.HANDLE
_kernel32.CloseHandle.argtypes = (wintypes.HANDLE,)
_kernel32.CloseHandle.restype = wintypes.BOOL


class RunState(StrEnum):
    RUNNING = "running"
    PAUSED = "paused"
    STOPPED = "stopped"


def get_state() -> RunState:
    """Read the stop-contract file; a missing/garbled file means running (fail-alive)."""
    try:
        # utf-8-sig tolerates a BOM (PowerShell 5.1 writes one with -Encoding utf8)
        raw = paths.STATE_FILE.read_text(encoding="utf-8-sig").strip().lower()
        return RunState(raw)
    except (OSError, ValueError):
        return RunState.RUNNING


def set_state(state: RunState) -> None:
    atomic_write_text(paths.STATE_FILE, state.value + "\n")


def touch_heartbeat() -> None:
    """Update the heartbeat file mtime; healthcheck reads staleness from mtime only."""
    try:
        paths.HEARTBEAT_FILE.write_text(str(time.time()), encoding="utf-8")
    except OSError:
        pass


def stop_requested() -> bool:
    """True when the supervisor asked this agent process to exit (control file)."""
    return (paths.STATE_DIR / "agent.control").exists()


def acquire_single_instance(name: str) -> int | None:
    """Create a named mutex; None means another instance already holds it.

    The OS releases the mutex on process death, so there is no stale-lock problem.
    """
    for ns in ("Global\\", "Local\\"):
        ctypes.set_last_error(0)
        handle = _kernel32.CreateMutexW(None, False, ns + name)
        if handle and ctypes.get_last_error() == ERROR_ALREADY_EXISTS:
            _kernel32.CloseHandle(handle)
            return None
        if handle:
            return handle
    return None
