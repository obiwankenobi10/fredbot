"""[PROTECTED] Policy invariants for every brain waking.

Asserted before each SDK session starts. A violated invariant is a tamper signal:
the waking is refused. This file is guarded by the CompanionGuard golden manifest.
"""
from __future__ import annotations

import os

from claude_agent_sdk import ClaudeAgentOptions

from agent.common.logging_setup import get_logger

LOG = get_logger("companion.policy", "agent.log")


class PolicyViolation(RuntimeError):
    """A waking was configured in a way the companion's policy forbids."""


def assert_waking_invariants(options: ClaudeAgentOptions) -> None:
    """Refuse to run a waking whose configuration violates the safety policy.

    Invariants:
    - permission_mode must be 'default' (the gate must be consulted)
    - can_use_tool must be set (deny-by-default gate present)
    - setting_sources must be [] (no inheritance of global bypassPermissions/hooks)
    - the bypass env var must not be present in this process or the child env
    - built-in Bash must never be enabled (Bash strings are unclassifiable by the gate)
    """
    if options.permission_mode != "default":
        raise PolicyViolation(f"permission_mode={options.permission_mode!r}, expected 'default'")
    if options.can_use_tool is None:
        raise PolicyViolation("can_use_tool gate is not attached")
    if options.setting_sources != []:
        raise PolicyViolation(f"setting_sources={options.setting_sources!r}, expected []")
    if os.environ.get("CLAUDE_CODE_BYPASS_ALL_PERMISSIONS"):
        raise PolicyViolation("CLAUDE_CODE_BYPASS_ALL_PERMISSIONS present in process env")
    # Node truthiness: ANY non-empty string (including "0") enables the bypass in the CLI.
    if options.env and options.env.get("CLAUDE_CODE_BYPASS_ALL_PERMISSIONS") not in (None, ""):
        raise PolicyViolation("bypass env var set non-empty in child env (Node treats any "
                              "non-empty string as truthy)")
    tools = options.tools if isinstance(options.tools, list) else []
    if "Bash" in tools:
        raise PolicyViolation("built-in Bash may never be enabled; use the constrained pc_tools shell")
    LOG.debug("waking invariants OK")
