"""Which tools of the owner's MCP servers has nobody reviewed yet?

    .venv\\Scripts\\python.exe tools\\list_server_tools.py            (every server)
    .venv\\Scripts\\python.exe tools\\list_server_tools.py sqlite-mcp  (some)

Fred may call a tool on an outside server freely only when it is on the reviewed list
(agent/core/read_tools.py); anything else needs the owner's tap on a card. This asks each
server for its tools and prints, per server, the tools that are NOT REVIEWED (with their
input names and description), and the listed ones the server no longer offers. Run it
after installing or updating a server, read the source of any tool that takes free text
or a path, then add the reads to read_tools.py. A human session runs this, never Fred.

No tool is called. Nothing is written except log lines, to a temporary folder.
"""
from __future__ import annotations

import asyncio
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from agent.common import paths  # noqa: E402 - must run before any logger is created

paths.LOGS_DIR = Path(tempfile.mkdtemp(prefix="companion-tools-logs-"))

from agent.actions import tool_call  # noqa: E402
from agent.core import capabilities, read_tools  # noqa: E402


async def review(server: str, gate: asyncio.Semaphore) -> list[str]:
    async with gate:
        try:
            found = await asyncio.wait_for(tool_call.learn_tools(server), 150)
        except Exception as e:  # noqa: BLE001 - a server that will not start is a finding
            return [f"## {server}: could not be asked ({type(e).__name__}: {str(e)[:120]})"]
    listed = read_tools.READ_TOOLS.get(server, frozenset())
    lines = [f"## {server}: {len(found)} tools, {len(listed & set(found))} reviewed as reads"]
    for name in sorted(set(found) - listed):
        tool = found[name]
        hints = [h for h, on in (("name looks like a write", capabilities.looks_like_write(name)),
                                 ("money", tool_call.moves_money(name, tool.description)),
                                 ("runs code", tool_call.runs_code(server, name, tool.description)))
                 if on]
        lines.append(f"  NOT REVIEWED  {name}({', '.join(sorted(tool.keys or []))})"
                     + (f"  [{'; '.join(hints)}]" if hints else "")
                     + f"\n      {tool.description[:200]}")
    for name in sorted(listed - set(found)):
        lines.append(f"  LISTED BUT GONE  {name}")
    return lines


async def main() -> int:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    servers = sys.argv[1:] or sorted(capabilities.load_server_specs())
    gate = asyncio.Semaphore(3)
    for lines in await asyncio.gather(*(review(s, gate) for s in servers)):
        print("\n".join(lines))
    closed = sorted(set(capabilities.CLOSED_SERVERS) | capabilities.DENIED_SERVERS)
    print(f"\nClosed to Fred, not asked: {', '.join(closed) or 'none'}")
    print(f"List last reviewed: {read_tools.REVIEWED}")
    return 0


if __name__ == "__main__":
    sys.exit(asyncio.run(main()))
