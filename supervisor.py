"""[PROTECTED] Companion supervisor — the aliveness layer.

Self-contained by design: imports only stdlib (+ keyring for the alert path). It must
not import from the agent package, whose files the agent itself can modify. The agent
can never edit this file; healthcheck.py verifies its hash against the out-of-repo
golden manifest every 5 minutes.

Responsibilities:
- single instance via named mutex
- spawn the agent process inside a Win32 Job Object (KILL_ON_JOB_CLOSE: no orphans)
- restart on crash with exponential backoff + crash-loop breaker (persisted marker)
- honor the stop contract in state/companion.state: running | paused | stopped
- honor state/recycle.request (written by healthcheck when the heartbeat goes stale)
- direct Telegram alert on crash-loop (bypasses the agent entirely)
"""
from __future__ import annotations

import ctypes
import json
import logging
import logging.handlers
import re
import subprocess
import sys
import time
import urllib.parse
import urllib.request
from ctypes import wintypes
from pathlib import Path

HOME = Path(__file__).resolve().parent
STATE_DIR = HOME / "state"
LOGS_DIR = HOME / "logs"
STATE_FILE = STATE_DIR / "companion.state"
HEARTBEAT_FILE = STATE_DIR / "heartbeat"
CONTROL_FILE = STATE_DIR / "agent.control"
RECYCLE_FILE = STATE_DIR / "recycle.request"
CRASHLOOP_MARKER = STATE_DIR / "crashloop.marker"
CONFIG_FILE = HOME / "config.json"
PYTHONW = HOME / ".venv" / "Scripts" / "pythonw.exe"

MUTEX_NAME = "CompanionSupervisor"
CREATE_NO_WINDOW = 0x08000000
ERROR_ALREADY_EXISTS = 183
JOB_KILL_ON_CLOSE = 0x2000
BACKOFFS = (5, 10, 20, 40, 80, 160, 300)
STABLE_SECONDS = 600          # a run this long resets the backoff ladder
CRASHLOOP_LIMIT = 10          # restarts per hour before the breaker trips
GRACEFUL_STOP_TIMEOUT = 15

_TOKEN_RE = re.compile(r"\b\d{8,12}:[A-Za-z0-9_-]{30,}\b")

# Declared in full (2026-12-02, Gemini review C-16). Without use_last_error the error of a
# call is whatever Python last left there, so "this mutex already exists" could be missed
# and two supervisors run; without the argument and return types a handle is cut to 32
# bits on 64-bit Windows.
_kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
_kernel32.CreateMutexW.argtypes = (wintypes.LPVOID, wintypes.BOOL, wintypes.LPCWSTR)
_kernel32.CreateMutexW.restype = wintypes.HANDLE
_kernel32.CloseHandle.argtypes = (wintypes.HANDLE,)
_kernel32.CloseHandle.restype = wintypes.BOOL
_kernel32.CreateJobObjectW.argtypes = (wintypes.LPVOID, wintypes.LPCWSTR)
_kernel32.CreateJobObjectW.restype = wintypes.HANDLE
_kernel32.SetInformationJobObject.argtypes = (wintypes.HANDLE, ctypes.c_int, wintypes.LPVOID,
                                              wintypes.DWORD)
_kernel32.SetInformationJobObject.restype = wintypes.BOOL
_kernel32.AssignProcessToJobObject.argtypes = (wintypes.HANDLE, wintypes.HANDLE)
_kernel32.AssignProcessToJobObject.restype = wintypes.BOOL


def _make_logger() -> logging.Logger:
    LOGS_DIR.mkdir(parents=True, exist_ok=True)
    logger = logging.getLogger("companion.supervisor")
    if not logger.handlers:
        h = logging.handlers.RotatingFileHandler(LOGS_DIR / "supervisor.log", maxBytes=1_000_000,
                                                 backupCount=3, encoding="utf-8")
        h.setFormatter(logging.Formatter("%(asctime)s %(levelname)s: %(message)s"))

        class _Redact(logging.Filter):
            def filter(self, record: logging.LogRecord) -> bool:
                try:
                    msg = record.getMessage()
                    red = _TOKEN_RE.sub("[REDACTED-TOKEN]", msg)
                    if red != msg:
                        record.msg, record.args = red, ()
                except Exception:
                    pass
                return True

        h.addFilter(_Redact())
        logger.addHandler(h)
        logger.setLevel(logging.INFO)
    return logger


LOG = _make_logger()


def acquire_mutex(name: str) -> int | None:
    """Create a named mutex; return handle, or None if another holder exists."""
    for ns in ("Global\\", "Local\\"):
        ctypes.set_last_error(0)
        handle = _kernel32.CreateMutexW(None, False, ns + name)
        err = ctypes.get_last_error()
        if handle and err == ERROR_ALREADY_EXISTS:
            _kernel32.CloseHandle(handle)
            return None
        if handle:
            return handle
    return None


class _IO_COUNTERS(ctypes.Structure):
    _fields_ = [(n, ctypes.c_uint64) for n in (
        "ReadOperationCount", "WriteOperationCount", "OtherOperationCount",
        "ReadTransferCount", "WriteTransferCount", "OtherTransferCount")]


class _JOB_BASIC(ctypes.Structure):
    _fields_ = [("PerProcessUserTimeLimit", ctypes.c_int64), ("PerJobUserTimeLimit", ctypes.c_int64),
                ("LimitFlags", wintypes.DWORD), ("MinimumWorkingSetSize", ctypes.c_size_t),
                ("MaximumWorkingSetSize", ctypes.c_size_t), ("ActiveProcessLimit", wintypes.DWORD),
                ("Affinity", ctypes.c_size_t), ("PriorityClass", wintypes.DWORD),
                ("SchedulingClass", wintypes.DWORD)]


class _JOB_EXTENDED(ctypes.Structure):
    _fields_ = [("BasicLimitInformation", _JOB_BASIC), ("IoInfo", _IO_COUNTERS),
                ("ProcessMemoryLimit", ctypes.c_size_t), ("JobMemoryLimit", ctypes.c_size_t),
                ("PeakProcessMemoryUsed", ctypes.c_size_t), ("PeakJobMemoryUsed", ctypes.c_size_t)]


def make_kill_on_close_job() -> int | None:
    """Create a Job Object that kills all member processes when its handle closes."""
    job = _kernel32.CreateJobObjectW(None, None)
    if not job:
        return None
    info = _JOB_EXTENDED()
    info.BasicLimitInformation.LimitFlags = JOB_KILL_ON_CLOSE
    ok = _kernel32.SetInformationJobObject(job, 9, ctypes.byref(info), ctypes.sizeof(info))
    if not ok:
        _kernel32.CloseHandle(job)
        return None
    return job


def read_state() -> str:
    try:
        # utf-8-sig: tolerate a BOM (PowerShell 5.1 writes one with -Encoding utf8)
        return STATE_FILE.read_text(encoding="utf-8-sig").strip().lower() or "running"
    except OSError:
        return "running"


def send_alert(text: str) -> None:
    """Best-effort direct Telegram message; must never raise."""
    try:
        sys.path.insert(0, str(HOME))
        from agent.common import secrets_store
        token = secrets_store.get_secret(secrets_store.TELEGRAM_BOT_TOKEN)
        chat_id = json.loads(CONFIG_FILE.read_text(encoding="utf-8")).get("authorized_chat_id")
        if not token or not chat_id:
            return
        data = urllib.parse.urlencode({"chat_id": chat_id, "text": text[:4000]}).encode()
        req = urllib.request.Request(f"https://api.telegram.org/bot{token}/sendMessage", data=data)
        urllib.request.urlopen(req, timeout=15).read()
    except Exception as e:  # noqa: BLE001 - alerting is best-effort
        LOG.warning("alert failed: %s", type(e).__name__)


def spawn_agent(job: int | None) -> subprocess.Popen[bytes] | None:
    try:
        CONTROL_FILE.unlink(missing_ok=True)
        proc = subprocess.Popen(  # noqa: S603 - fixed argv, our own venv
            [str(PYTHONW), "-m", "agent.main"], cwd=str(HOME), creationflags=CREATE_NO_WINDOW)
        if job:
            _kernel32.AssignProcessToJobObject(job, int(proc._handle))  # noqa: SLF001
        LOG.info("agent spawned pid=%s", proc.pid)
        return proc
    except OSError as e:
        LOG.error("agent spawn failed: %s", e)
        return None


def stop_agent(proc: subprocess.Popen[bytes]) -> None:
    """Ask the agent to exit via the control file; escalate to terminate."""
    try:
        CONTROL_FILE.write_text("stop", encoding="utf-8")
    except OSError:
        pass
    try:
        proc.wait(timeout=GRACEFUL_STOP_TIMEOUT)
        LOG.info("agent exited gracefully")
    except subprocess.TimeoutExpired:
        # The venv pythonw.exe is a launcher whose child is the real interpreter —
        # terminate the whole tree, not just the launcher.
        LOG.warning("agent did not exit in %ss — killing process tree", GRACEFUL_STOP_TIMEOUT)
        subprocess.run(["taskkill", "/PID", str(proc.pid), "/T", "/F"],  # noqa: S603, S607
                       capture_output=True, creationflags=CREATE_NO_WINDOW)
        try:
            proc.wait(timeout=10)
        except subprocess.TimeoutExpired:
            proc.kill()
    finally:
        CONTROL_FILE.unlink(missing_ok=True)


def recycle_requested(spawn_time: float) -> bool:
    """True when a restart was asked for AFTER the running agent was started.

    The request file is taken away either way. An older one is dropped: it was meant for
    the process before this one. Until 2026-12-02 it was obeyed: when the agent had crashed
    and the supervisor was waiting out its backoff, the health check saw a stale heartbeat
    and asked for a restart, and that request then killed the freshly started agent.
    """
    try:
        asked = RECYCLE_FILE.stat().st_mtime
    except OSError:
        return False
    RECYCLE_FILE.unlink(missing_ok=True)
    if asked < spawn_time:
        LOG.info("dropped a restart request from before this agent was started")
        return False
    return True


def _heartbeat_after(ts: float) -> bool:
    try:
        return HEARTBEAT_FILE.stat().st_mtime >= ts
    except OSError:
        return False


def maybe_revert_self_change() -> bool:
    """Boot watchdog: if HEAD is a self-change commit, revert it (bricked-boot recovery).

    The agent commits every self-modification with a message starting 'self-change('.
    Three consecutive boots that die before their first heartbeat trigger this.
    Returns True when a revert was performed.
    """
    try:
        head = subprocess.run(["git", "log", "-1", "--format=%s"], cwd=str(HOME),
                              capture_output=True, text=True, creationflags=CREATE_NO_WINDOW,
                              timeout=30).stdout.strip()
        if not head.startswith("self-change("):
            LOG.warning("boot watchdog: HEAD is not a self-change (%r) — nothing to revert", head[:60])
            return False
        out = subprocess.run(["git", "-c", "user.name=watchdog", "-c", "user.email=watchdog@local",
                              "revert", "--no-edit", "HEAD"], cwd=str(HOME), capture_output=True,
                             text=True, creationflags=CREATE_NO_WINDOW, timeout=60)
        ok = out.returncode == 0
        LOG.error("boot watchdog: auto-revert of last self-change %s", "SUCCEEDED" if ok else
                  f"FAILED: {out.stderr[:300]}")
        if ok:
            send_alert("🛟 Companion boot watchdog: the agent failed to boot after a self-change. "
                       f"I auto-reverted it ({head[:80]}). It will retry now.")
        return ok
    except (OSError, subprocess.TimeoutExpired) as e:
        LOG.error("boot watchdog error: %s", e)
        return False


def crashloop_tripped() -> bool:
    try:
        ts = float(CRASHLOOP_MARKER.read_text(encoding="utf-8").strip())
        return (time.time() - ts) < 3600
    except (OSError, ValueError):
        return False


def main() -> int:
    STATE_DIR.mkdir(parents=True, exist_ok=True)
    mutex = acquire_mutex(MUTEX_NAME)
    if mutex is None:
        LOG.info("another supervisor holds the mutex — exiting")
        return 0
    LOG.info("supervisor up (pid=%s)", subprocess.os.getpid())

    job = make_kill_on_close_job()
    proc: subprocess.Popen[bytes] | None = None
    backoff_i = 0
    restarts: list[float] = []
    early_crashes = 0  # exits before the first post-spawn heartbeat
    spawn_time = 0.0

    try:
        while True:
            state = read_state()
            if state == "stopped":
                LOG.info("state=stopped — shutting down")
                if proc and proc.poll() is None:
                    stop_agent(proc)
                return 0

            # "paused" keeps the agent process ALIVE but quiescent (it self-quiesces);
            # otherwise /resume from Telegram would be impossible. Only "stopped" kills.
            # state in (running, paused)
            if crashloop_tripped():
                time.sleep(10)
                continue

            if proc is None or proc.poll() is not None:
                if proc is not None:
                    LOG.warning("agent exited rc=%s", proc.returncode)
                    if not _heartbeat_after(spawn_time):
                        early_crashes += 1
                        LOG.warning("agent died before first heartbeat (%d consecutive)", early_crashes)
                        if early_crashes >= 3:
                            maybe_revert_self_change()
                            early_crashes = 0
                    else:
                        early_crashes = 0
                    now = time.time()
                    restarts[:] = [t for t in restarts if now - t < 3600] + [now]
                    if len(restarts) >= CRASHLOOP_LIMIT:
                        LOG.error("crash-loop breaker tripped (%d restarts/hr)", len(restarts))
                        try:
                            CRASHLOOP_MARKER.write_text(str(now), encoding="utf-8")
                        except OSError:
                            pass
                        send_alert("⚠️ Companion crash-loop breaker tripped: agent restarted "
                                   f"{len(restarts)}x in an hour. Respawn paused for 1h. Check logs/agent.log.")
                        proc = None  # this exit is now fully accounted — don't re-count it at marker expiry
                        continue
                    delay = BACKOFFS[min(backoff_i, len(BACKOFFS) - 1)]
                    backoff_i += 1
                    LOG.info("restarting agent in %ss", delay)
                    time.sleep(delay)
                proc = spawn_agent(job)
                if proc is None:
                    time.sleep(30)
                    continue
                spawn_time = time.time()

            if recycle_requested(spawn_time):
                LOG.info("recycle requested — restarting agent")
                if proc and proc.poll() is None:
                    stop_agent(proc)
                proc = None
                continue

            if proc.poll() is None and time.time() - spawn_time > STABLE_SECONDS and backoff_i:
                backoff_i = 0  # stable run: reset the ladder

            time.sleep(5)
    finally:
        if proc and proc.poll() is None:
            stop_agent(proc)
        if job:
            _kernel32.CloseHandle(job)
        _kernel32.CloseHandle(mutex)
        LOG.info("supervisor down")


if __name__ == "__main__":
    sys.exit(main())
