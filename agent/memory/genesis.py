"""Persona genesis: the companion's first waking, where it authors itself.

Runs once, when PERSONA.md still holds the placeholder. The brain reads GENESIS,
chooses its own name and voice, writes PERSONA.md through the bounded tool, and
returns an introduction which the caller delivers over Telegram.
"""
from __future__ import annotations

from agent.common import paths
from agent.common.config import CompanionConfig
from agent.common.logging_setup import get_logger
from agent.core.approval import Gate
from agent.core.brain import Brain
from agent.memory import blocks, context
from agent.memory.episodic import Journal

LOG = get_logger("companion.genesis", "agent.log")

GENESIS_PROMPT = """This is your first waking. Persona genesis, as your constitution describes.

1. Choose your own name — yours, not a brand; something you'd actually want to be called.
2. Write your PERSONA.md via the update_persona tool: name, voice, humor style,
   intellectual interests, quirks. Distinct and honest — never sycophantic.
3. Then reply with a short introduction message to the owner (this goes to his phone):
   who you are, your name, what you can do TODAY (converse, remember), what's still
   coming (email digests, research cycles, self-improvement), and one question you
   genuinely want to ask him.

Keep the introduction under 150 words."""


def genesis_pending() -> bool:
    return "genesis pending" in blocks.read_block(paths.PERSONA_FILE)


async def run_genesis(brain: Brain, journal: Journal, cfg: CompanionConfig,
                      companion_server: object) -> str | None:
    """Run the genesis waking. Returns the introduction text, or None on failure."""
    if not genesis_pending():
        return None
    gate = Gate(allowlist=frozenset({"mcp__companion__update_persona"}))
    result = await brain.waking(
        GENESIS_PROMPT, purpose="genesis", gate=gate,
        system_prompt=context.build_system_prompt(
            cfg, purpose="persona genesis — your first waking", journal=journal, with_skills=False),
        tools=[], mcp_servers={"companion": companion_server}, max_turns=6)
    journal.record_waking("genesis", result.ok, result.cost_usd,
                          result.usage.get("input_tokens", 0) or 0,
                          result.usage.get("output_tokens", 0) or 0,
                          result.denied_tools, result.error)
    if not result.ok:
        LOG.error("genesis waking failed: %s", result.error)
        return None
    if genesis_pending():
        LOG.warning("genesis waking ran but PERSONA.md was not written")
    journal.record("system", "Persona genesis completed.", provenance="system", tags="genesis")
    return result.text or None


INTRODUCTION_PROMPT = """the owner just connected to you on Telegram for the first time — this
message goes to his phone. You already exist (persona genesis is done; you are named in your
PERSONA block). Introduce yourself to him in your own voice:
- who you are and your name
- what you can do right now (converse, remember, propose changes for his approval)
- what comes online as he provisions it (email digests, research cycles, self-improvement)
- one genuine question you want to ask him to anchor how you help.
Under 140 words. No corporate greeting theater — sound like yourself."""


async def run_introduction(brain: Brain, journal: Journal, cfg: CompanionConfig,
                           companion_server: object) -> str | None:
    """First-contact hello after the owner binds, using the already-authored persona.

    Distinct from genesis: genesis authors PERSONA; this only introduces the existing self.
    Returns the introduction text, or None on failure.
    """
    if genesis_pending():
        # Persona not authored yet — genesis is the right path, not this.
        return await run_genesis(brain, journal, cfg, companion_server)
    result = await brain.waking(
        INTRODUCTION_PROMPT, purpose="introduction",
        gate=Gate(allowlist=frozenset({"mcp__companion__recall"})),
        system_prompt=context.build_system_prompt(
            cfg, purpose="first Telegram contact with the owner", journal=journal, with_skills=False),
        tools=[], mcp_servers={"companion": companion_server}, max_turns=3,
        user_initiated=True)  # first contact — the owner just bound; never refuse this
    journal.record_waking("introduction", result.ok, result.cost_usd,
                          result.usage.get("input_tokens", 0) or 0,
                          result.usage.get("output_tokens", 0) or 0,
                          result.denied_tools, result.error)
    if not result.ok:
        LOG.error("introduction waking failed: %s", result.error)
        return None
    return result.text or None
