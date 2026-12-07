"""Every @tool defined must actually be registered on the MCP server.

Regression: write_file, queue_source and list_queue were fully implemented but left out
of create_sdk_mcp_server's tools list, so Fred correctly reported it had no such tools
while the code sat there looking complete. Defining a tool and shipping a tool are two
different things.
"""
from __future__ import annotations

import ast
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

SRC = (Path(__file__).resolve().parents[1] / "agent" / "core" / "companion_tools.py").read_text(
    encoding="utf-8")


def _defined_tool_names() -> set[str]:
    """Function names carrying an @tool decorator."""
    tree = ast.parse(SRC)
    found: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.AsyncFunctionDef):
            for dec in node.decorator_list:
                if isinstance(dec, ast.Call) and getattr(dec.func, "id", "") == "tool":
                    found.add(node.name)
    return found


def _registered_tool_names() -> set[str]:
    m = re.search(r"create_sdk_mcp_server\((.*?)\)\s*$", SRC, re.DOTALL | re.MULTILINE)
    assert m, "create_sdk_mcp_server call not found"
    block = m.group(1)
    inner = block[block.index("tools=[") + len("tools=["):]
    inner = inner[:inner.index("]")]
    return {n.strip() for n in inner.split(",") if n.strip()}


def test_every_defined_tool_is_registered():
    defined, registered = _defined_tool_names(), _registered_tool_names()
    missing = defined - registered
    assert not missing, f"defined but NOT shipped to the model: {sorted(missing)}"


def test_no_phantom_registrations():
    extra = _registered_tool_names() - _defined_tool_names()
    assert not extra, f"registered but not defined: {sorted(extra)}"


def test_the_new_capabilities_are_shipped():
    """The owner asked for these specifically."""
    registered = _registered_tool_names()
    for name in ("write_file", "queue_source", "list_queue", "stage_code_change",
                 "close_queue_item"):
        assert name in registered, f"{name} is not reaching the model"
