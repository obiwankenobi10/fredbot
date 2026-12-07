"""Local CLI client for the running companion.

Run:  .venv\\Scripts\\python.exe -m agent.interfaces.cli
Talks to the agent's loopback server (local_server.py) using the per-boot token in
state/cli.token. Same brain, same memory as Telegram — just a local console.
"""
from __future__ import annotations

import socket
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from agent.common import paths  # noqa: E402


def send(message: str) -> str:
    token_file = paths.STATE_DIR / "cli.token"
    if not token_file.is_file():
        return "(agent not running, or local server not started)"
    port_s, token = token_file.read_text(encoding="utf-8").splitlines()[:2]
    with socket.create_connection(("127.0.0.1", int(port_s)), timeout=660) as sock:
        sock.sendall(f"{token}\n{message}\n".encode())
        chunks = []
        while True:
            data = sock.recv(65536)
            if not data:
                break
            chunks.append(data)
    return b"".join(chunks).decode("utf-8", "replace")


def main() -> int:
    print("companion CLI — empty line to exit")
    while True:
        try:
            line = input("you> ").strip()
        except (EOFError, KeyboardInterrupt):
            return 0
        if not line:
            return 0
        print(send(line))


if __name__ == "__main__":
    sys.exit(main())
