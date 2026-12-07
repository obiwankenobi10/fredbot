"""companion.exe — thin launcher: wake the companion up from a double-click.

Frozen with PyInstaller (onedir). Deliberately tiny: the real agent stays live venv
source (a frozen agent couldn't self-improve). This exe just: fixes the frozen-app
DLL-dir sabotage, sets state=running, ensures the scheduled tasks exist, starts the
CompanionAgent task, and reports status.
"""
from __future__ import annotations

import ctypes
import os
import subprocess
import sys
import time
from pathlib import Path

CREATE_NO_WINDOW = 0x08000000


def home() -> Path:
    # onedir layout: <companion>/launcher/dist/companion/companion.exe -> parents[3]
    if getattr(sys, "frozen", False):
        return Path(sys.executable).resolve().parents[3]
    return Path(__file__).resolve().parents[1]


def clean_env() -> dict[str, str]:
    """Children must not inherit PyInstaller's DLL dir or _MEIPASS PATH entries."""
    env = dict(os.environ)
    meipass = getattr(sys, "_MEIPASS", None)
    if meipass:
        env["PATH"] = os.pathsep.join(
            p for p in env.get("PATH", "").split(os.pathsep) if meipass not in p)
    env.pop("CLAUDE_CODE_BYPASS_ALL_PERMISSIONS", None)
    return env


def main() -> int:
    if getattr(sys, "frozen", False):
        ctypes.windll.kernel32.SetDllDirectoryW(None)  # undo bootloader's SetDllDirectoryW
    h = home()
    state = h / "state"
    state.mkdir(parents=True, exist_ok=True)
    (state / "companion.state").write_text("running\n", encoding="utf-8")
    env = clean_env()

    query = subprocess.run(["schtasks", "/query", "/tn", "CompanionAgent"],
                           capture_output=True, creationflags=CREATE_NO_WINDOW, env=env)
    if query.returncode != 0:
        print("Scheduled tasks missing — installing…")
        subprocess.run(["powershell", "-ExecutionPolicy", "Bypass", "-File",
                        str(h / "tools" / "install_tasks.ps1")],
                       creationflags=CREATE_NO_WINDOW, env=env)
    subprocess.run(["schtasks", "/run", "/tn", "CompanionAgent"], capture_output=True,
                   creationflags=CREATE_NO_WINDOW, env=env)

    print("Companion: waking up…")
    heartbeat = state / "heartbeat"
    for _ in range(30):
        time.sleep(1)
        try:
            if time.time() - heartbeat.stat().st_mtime < 40:
                print("Companion is alive. Talk to it on Telegram, or run: "
                      ".venv\\Scripts\\python.exe -m agent.interfaces.cli")
                time.sleep(2)
                return 0
        except OSError:
            pass
    print("No heartbeat yet — check logs\\supervisor.log and logs\\agent.log")
    time.sleep(4)
    return 1


if __name__ == "__main__":
    sys.exit(main())
