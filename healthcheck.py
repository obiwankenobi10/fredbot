"""[PROTECTED] Companion health check — runs every 5 minutes from Task Scheduler.

Self-contained (stdlib + keyring only). Duties:
1. No-op unless state == running (the stop contract — never fight an intentional stop).
2. Supervisor mutex absent -> start the supervisor.
3. Heartbeat stale (>3 min) while supervisor alive -> write recycle.request.
4. Verify [PROTECTED] file hashes against the out-of-repo golden manifest
   (~/CompanionGuard); restore from golden copies + alert on mismatch.
   Restores come from golden copies, never from git — the agent writes that repo.

Writes its own healthcheck.log: one rotating log file per writer process.
"""
from __future__ import annotations

import ctypes
import hashlib
import json
import logging
import logging.handlers
import os
import re
import shutil
import subprocess
import sys
import time
import urllib.parse
import urllib.request
from pathlib import Path

HOME = Path(__file__).resolve().parent
STATE_DIR = HOME / "state"
LOGS_DIR = HOME / "logs"
STATE_FILE = STATE_DIR / "companion.state"
HEARTBEAT_FILE = STATE_DIR / "heartbeat"
RECYCLE_FILE = STATE_DIR / "recycle.request"
CONFIG_FILE = HOME / "config.json"
PYTHONW = HOME / ".venv" / "Scripts" / "pythonw.exe"
# In the home folder, not under %LOCALAPPDATA%: see agent/common/paths.py (2026-11-29).
GUARD_DIR = Path(os.environ.get("FRED_GUARD_DIR") or Path.home() / "FredGuard")
GUARD_MANIFEST = GUARD_DIR / "manifest.json"
GUARD_GOLDEN = GUARD_DIR / "golden"
GUARD_ALERT_FILE = STATE_DIR / "guard_alert.day"

MUTEX_NAME = "CompanionSupervisor"
SYNCHRONIZE = 0x00100000
CREATE_NO_WINDOW = 0x08000000
HEARTBEAT_STALE_SECONDS = 180

_TOKEN_RE = re.compile(r"\b\d{8,12}:[A-Za-z0-9_-]{30,}\b")
_kernel32 = ctypes.windll.kernel32


def _make_logger() -> logging.Logger:
    LOGS_DIR.mkdir(parents=True, exist_ok=True)
    logger = logging.getLogger("companion.healthcheck")
    if not logger.handlers:
        h = logging.handlers.RotatingFileHandler(LOGS_DIR / "healthcheck.log", maxBytes=500_000,
                                                 backupCount=2, encoding="utf-8")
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


def read_state() -> str:
    try:
        # utf-8-sig: tolerate a BOM (PowerShell 5.1 writes one with -Encoding utf8)
        return STATE_FILE.read_text(encoding="utf-8-sig").strip().lower() or "running"
    except OSError:
        return "running"


def supervisor_alive() -> bool:
    for ns in ("Global\\", "Local\\"):
        h = _kernel32.OpenMutexW(SYNCHRONIZE, False, ns + MUTEX_NAME)
        if h:
            _kernel32.CloseHandle(h)
            return True
    return False


def send_alert(text: str) -> None:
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
    except Exception as e:  # noqa: BLE001
        LOG.warning("alert failed: %s", type(e).__name__)


def sha256_of(path: Path) -> str | None:
    try:
        return hashlib.sha256(path.read_bytes()).hexdigest()
    except OSError:
        return None


def alert_once_a_day(text: str) -> None:
    """Send an alert at most once per calendar day (a warning in a log nobody reads is silence)."""
    today = time.strftime("%Y-%m-%d")
    try:
        if GUARD_ALERT_FILE.read_text(encoding="utf-8").strip() == today:
            return
    except OSError:
        pass
    send_alert(text)
    try:
        GUARD_ALERT_FILE.write_text(today, encoding="utf-8")
    except OSError as e:
        LOG.error("could not record the guard alert: %s", e)


def verify_guard() -> None:
    """Compare protected files to the golden manifest; restore + alert on mismatch."""
    try:
        manifest: dict[str, str] = json.loads(GUARD_MANIFEST.read_text(encoding="utf-8"))
        if not isinstance(manifest, dict) or not manifest:
            raise ValueError("empty manifest")
    except (OSError, ValueError):
        LOG.warning("guard manifest missing/unreadable — run tools/guard_update.py")
        alert_once_a_day("🛡️ Fred's file guard is off: its list of protected files cannot be read, "
                         "so nothing is being checked. Run tools\\guard_update.py on the PC.")
        return
    tampered: list[str] = []
    for path_str, expected in manifest.items():
        target = Path(path_str)
        actual = sha256_of(target)
        if actual == expected:
            continue
        golden = GUARD_GOLDEN / target.name
        if sha256_of(golden) == expected:
            try:
                shutil.copy2(golden, target)
                tampered.append(target.name)
                LOG.error("PROTECTED FILE RESTORED from golden: %s (was %s)", target, actual or "MISSING")
            except OSError as e:
                LOG.error("restore FAILED for %s: %s", target, e)
                tampered.append(f"{target.name} (RESTORE FAILED)")
        else:
            LOG.error("golden copy for %s is itself bad — manual intervention needed", target.name)
            tampered.append(f"{target.name} (NO VALID GOLDEN)")
    if tampered:
        send_alert("🛡️ Companion guard: protected files did not match the golden manifest and were "
                   f"restored: {', '.join(tampered)}. If this wasn't you, investigate logs/healthcheck.log.")


def main() -> int:
    # Guard both "running" and "paused" (a paused agent stays alive, just quiescent);
    # only an intentional "stopped" makes the healthcheck stand down.
    if read_state() == "stopped":
        return 0

    verify_guard()

    if not supervisor_alive():
        LOG.warning("supervisor mutex absent — starting supervisor")
        try:
            subprocess.Popen([str(PYTHONW), str(HOME / "supervisor.py")], cwd=str(HOME),  # noqa: S603
                             creationflags=CREATE_NO_WINDOW)
        except OSError as e:
            LOG.error("failed to start supervisor: %s", e)
            send_alert(f"🚨 Companion healthcheck could not start the supervisor: {e}")
        return 0

    try:
        age = time.time() - HEARTBEAT_FILE.stat().st_mtime
    except OSError:
        age = None
    if age is not None and age > HEARTBEAT_STALE_SECONDS:
        LOG.warning("heartbeat stale (%.0fs) — requesting agent recycle", age)
        try:
            RECYCLE_FILE.write_text("stale-heartbeat", encoding="utf-8")
        except OSError as e:
            LOG.error("could not write recycle request: %s", e)
    return 0


if __name__ == "__main__":
    sys.exit(main())
