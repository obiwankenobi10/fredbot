"""Measure the per-turn token cost of EVERY MCP server, one at a time.

This number is paid on every turn of every waking the server is attached to, so it is
the highest-leverage constant in the system. Measured, never estimated.
"""
import asyncio, json, sys
sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parents[1]))
from agent.common import config
from agent.core.approval import Gate
from agent.core.brain import Brain
from agent.core.capabilities import load_server_specs

PROMPT = "Reply with exactly one word: ack. Do not use any tool."
SYS = "You are a test harness. Answer in one word."

async def main():
    brain = Brain(config.load())
    specs = load_server_specs()
    gate = Gate(allowlist=[])

    async def probe(servers):
        r = await brain.waking(PROMPT, purpose="schema-probe", gate=gate, system_prompt=SYS,
                               tools=[], mcp_servers=servers, max_turns=1, user_initiated=True)
        u = r.usage or {}
        return (u.get("input_tokens", 0) or 0) + (u.get("output_tokens", 0) or 0)

    base = await probe({})
    print(f"baseline (no servers): {base:,} tokens/turn\n")
    print(f"{'server':28s} {'tokens/turn':>12s}   cost of 16 turns")
    out = {}
    for name in sorted(specs):
        try:
            tok = await probe({name: specs[name]})
        except Exception as e:
            print(f"{name:28s} {'FAILED':>12s}   {type(e).__name__}")
            continue
        cost = max(0, tok - base)
        out[name] = cost
        print(f"{name:28s} {cost:12,d}   {cost*16:12,d}")
    print()
    print("total if ALL attached:", f"{sum(out.values()):,} tokens/turn")
    from pathlib import Path
    (Path(__file__).resolve().parents[1] / "state" / "server_costs.json").write_text(json.dumps(out, indent=2), encoding="utf-8")

asyncio.run(main())
