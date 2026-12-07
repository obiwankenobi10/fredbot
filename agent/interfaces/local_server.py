"""Local CLI channel: token-authenticated loopback server inside the agent.

The agent is a headless pythonw process, so the local interface is a separate client
(cli.py) talking to this server over 127.0.0.1. Auth: a per-boot random token written
to state/cli.token (same-user file). Protocol: one line token, one line message ->
response bytes, connection closes.
"""
from __future__ import annotations

import asyncio
import secrets as pysecrets
from collections.abc import Awaitable, Callable

from agent.common import paths
from agent.common.logging_setup import get_logger

LOG = get_logger("companion.localsrv", "agent.log")

PORT = 48620
TOKEN_FILE = paths.STATE_DIR / "cli.token"


class LocalServer:
    def __init__(self, on_message: Callable[[str], Awaitable[str]]) -> None:
        self.on_message = on_message
        self.token = pysecrets.token_hex(16)
        self._server: asyncio.AbstractServer | None = None

    async def start(self) -> None:
        TOKEN_FILE.write_text(f"{PORT}\n{self.token}", encoding="utf-8")
        self._server = await asyncio.start_server(self._handle, "127.0.0.1", PORT)
        LOG.info("local CLI server up on 127.0.0.1:%d", PORT)

    async def stop(self) -> None:
        if self._server:
            self._server.close()
            await self._server.wait_closed()
        TOKEN_FILE.unlink(missing_ok=True)

    async def _handle(self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        try:
            token = (await asyncio.wait_for(reader.readline(), 10)).decode("utf-8", "replace").strip()
            if token != self.token:
                LOG.warning("local CLI: bad token — dropped")
                writer.close()
                return
            message = (await asyncio.wait_for(reader.readline(), 10)).decode("utf-8", "replace").strip()
            if not message:
                writer.close()
                return
            try:
                reply = await self.on_message(message)
            except Exception as e:  # noqa: BLE001
                LOG.exception("local CLI on_message failed")
                reply = f"(error: {type(e).__name__})"
            writer.write(reply.encode("utf-8"))
            await writer.drain()
        except (TimeoutError, ConnectionError):
            pass
        finally:
            try:
                writer.close()
            except Exception:  # noqa: BLE001
                pass
