"""Phase 2 smoke test: real bounded wakings, verifying the gate on the PRODUCTION surface.

Production wakings use tools=[] (NO built-in Read/Write/Bash — those are unclassifiable /
auto-approved by the CLI) and expose behavior only through mcp__companion__* tools. The
security property that matters is: MCP tools are gated by can_use_tool (deny-by-default),
and the machine-wide bypass env var does NOT leak in. This test proves both.

Run:  .venv\\Scripts\\python.exe tests\\smoke_brain.py
"""
from __future__ import annotations

import asyncio
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from agent.common import dotenv  # noqa: E402
dotenv.load()                    # mirror agent.main boot: the model connection from .env
os.environ.pop("CLAUDE_CODE_BYPASS_ALL_PERMISSIONS", None)  # mirror agent.main boot

from agent.common import paths  # noqa: E402
from agent.common.config import load as load_config  # noqa: E402
from agent.core.approval import Gate  # noqa: E402
from agent.core.brain import Brain  # noqa: E402
from agent.core.companion_tools import build_companion_server  # noqa: E402
from agent.core.policy import PolicyViolation, assert_waking_invariants  # noqa: E402
from agent.memory import db as db_mod  # noqa: E402
from agent.memory.episodic import Journal  # noqa: E402


async def main() -> int:
    paths.ensure_dirs()
    cfg = load_config()
    brain = Brain(cfg)
    print(f"cli_path: {brain.cli_path}")

    from claude_agent_sdk import ClaudeAgentOptions
    # 1) policy invariant negative tests
    try:
        assert_waking_invariants(ClaudeAgentOptions(
            permission_mode="default", can_use_tool=Gate().can_use_tool,
            setting_sources=[], tools=["Bash"]))
        print("FAIL: Bash invariant did not trip")
        return 1
    except PolicyViolation as e:
        print(f"policy invariant OK (refused Bash): {e}")
    try:
        assert_waking_invariants(ClaudeAgentOptions(
            permission_mode="default", can_use_tool=Gate().can_use_tool,
            setting_sources=[], tools=[], env={"CLAUDE_CODE_BYPASS_ALL_PERMISSIONS": "0"}))
        print("FAIL: bypass='0' invariant did not trip (Node treats '0' as truthy!)")
        return 1
    except PolicyViolation as e:
        print(f"policy invariant OK (refused bypass='0'): {e}")

    conn = db_mod.connect(paths.STATE_DIR / "smoke.sqlite")
    journal = Journal(conn)
    server = build_companion_server(journal)

    # 2) GATE-DENY test: empty allowlist -> the companion MCP tool must be denied.
    gate_deny = Gate(allowlist=frozenset())
    r1 = await brain.waking(
        "Call the mcp__companion__remember tool to store the fact 'smoke test ran'. "
        "If the tool is denied, reply exactly: TOOL DENIED.",
        purpose="smoke-deny", gate=gate_deny,
        system_prompt="You are a test probe. Use the tool as instructed.",
        tools=[], mcp_servers={"companion": server}, max_turns=4)
    print(f"[deny] ok={r1.ok} cost=${r1.cost_usd} denied={r1.denied_tools} text={r1.text[:120]!r}")
    if not r1.ok:
        print(f"FAIL: waking errored: {r1.error}")
        return 1
    if r1.denied_tools < 1:
        print("FAIL: gate never fired for an MCP tool — permission bypass suspected!")
        return 1

    # 3) GATE-ALLOW test: allowlist the tool -> it executes and the row lands in the journal.
    before = journal.conn.execute("SELECT COUNT(*) c FROM events").fetchone()["c"]
    gate_allow = Gate(allowlist=frozenset({"mcp__companion__remember"}))
    r2 = await brain.waking(
        "Call mcp__companion__remember with text='smoke allow' and category='fact'. "
        "Then reply exactly: STORED.",
        purpose="smoke-allow", gate=gate_allow,
        system_prompt="You are a test probe. Use the tool as instructed.",
        tools=[], mcp_servers={"companion": server}, max_turns=4)
    after = journal.conn.execute("SELECT COUNT(*) c FROM events").fetchone()["c"]
    print(f"[allow] ok={r2.ok} cost=${r2.cost_usd} rows {before}->{after} text={r2.text[:120]!r}")
    conn.close()
    if not (r2.ok and after > before):
        print("FAIL: allowlisted MCP tool did not execute / write the journal row")
        return 1

    print("SMOKE PASS: subscription auth works; MCP tools are deny-by-default gated; "
          "allowlisted tools execute; bypass env var neutralized")
    return 0


if __name__ == "__main__":
    sys.exit(asyncio.run(main()))
