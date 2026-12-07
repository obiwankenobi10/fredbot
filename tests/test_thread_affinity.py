"""sqlite connections are bound to the thread that created them.

WHY THIS FILE EXISTS: job_resolve_bets handed the event loop's journal to
asyncio.to_thread and failed 487 CONSECUTIVE TIMES over 25 days with
`sqlite3.ProgrammingError: SQLite objects created in a thread can only be used in that
same thread`. The prediction ledger was dead from the day it shipped, and nothing noticed:

  - 203 tests passed, because every one of them calls resolve_due on the main thread.
  - The scheduler logged each traceback and carried on, by design, so the symptom was
    silence rather than an alarm.
  - Fred read the silence as "nothing is changing" and backed its own wakings off to
    8-hour gaps, which is what finally made it look dead from outside.

A functional test of the happy path would not have caught this. The guard below is
structural: it fails if ANY to_thread call site is handed a shared journal again.
"""
from __future__ import annotations

import ast
import asyncio
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pytest

from agent.core import bets
from agent.memory import db as db_mod
from agent.memory.episodic import Journal

AGENT_DIR = Path(__file__).resolve().parents[1] / "agent"


def _dotted(node: ast.AST) -> str:
    """`self.journal.conn` for an attribute chain, `journal` for a name, '' otherwise."""
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.Attribute):
        head = _dotted(node.value)
        return f"{head}.{node.attr}" if head else ""
    return ""


def _shared(name: str) -> bool:
    return any(part in ("journal", "conn") or part.endswith(("_journal", "_conn"))
               for part in name.lower().split("."))


def _touches_db(func: ast.AST, methods: dict[str, ast.AST], seen: set[str]) -> bool:
    """True when a method's body, or a method of the same class it calls, uses
    self.journal or self.conn."""
    for node in ast.walk(func):
        if isinstance(node, ast.Attribute) and _dotted(node).startswith(
                ("self.journal", "self.conn")):
            return True
        if (isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)
                and _dotted(node.func.value) == "self" and node.func.attr in methods
                and node.func.attr not in seen):
            seen.add(node.func.attr)
            if _touches_db(methods[node.func.attr], methods, seen):
                return True
    return False


def _to_thread_calls() -> list[tuple[str, int, list[str]]]:
    """Every asyncio.to_thread(...) call in the package, with what it hands to the thread:
    names, attribute chains (self.journal), keyword values, and for a bound method
    (self._fetch_x) the mark "<method> uses the database" when its body does.

    Until 2026-12-02 only bare names among the positional arguments were looked at, so
    `to_thread(self._fetch_x, budget)` passed although _fetch_x wrote through self.journal.
    """
    found: list[tuple[str, int, list[str]]] = []
    for path in AGENT_DIR.rglob("*.py"):
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        methods_by_class: dict[int, dict[str, ast.AST]] = {}
        owner: dict[int, int] = {}
        for cls in ast.walk(tree):
            if isinstance(cls, ast.ClassDef):
                methods = {f.name: f for f in cls.body
                           if isinstance(f, (ast.FunctionDef, ast.AsyncFunctionDef))}
                methods_by_class[id(cls)] = methods
                for inner in ast.walk(cls):
                    owner[id(inner)] = id(cls)
        for node in ast.walk(tree):
            if not isinstance(node, ast.Call):
                continue
            fn = node.func
            if not (isinstance(fn, ast.Attribute) and fn.attr == "to_thread"):
                continue
            handed = [_dotted(a) for a in [*node.args, *(k.value for k in node.keywords)]]
            names = [h for h in handed[1:] if h]            # the arguments of the call
            target = node.args[0] if node.args else None
            methods = methods_by_class.get(owner.get(id(node), 0), {})
            if (isinstance(target, ast.Attribute) and _dotted(target.value) == "self"
                    and target.attr in methods
                    and _touches_db(methods[target.attr], methods, {target.attr})):
                names.append(f"self.{target.attr} uses the database (journal)")
            elif isinstance(target, ast.Name) and _shared(target.id):
                names.append(target.id)
            found.append((path.name, node.lineno, names))
    return found


def test_no_to_thread_call_borrows_a_shared_journal():
    """The structural guard. This is the test that was missing for 25 days."""
    offenders = [(f, ln, names) for f, ln, names in _to_thread_calls()
                 if any(_shared(n) or "uses the database" in n for n in names)]
    assert not offenders, (
        "asyncio.to_thread was handed a shared sqlite-backed object:\n"
        + "\n".join(f"  {f}:{ln} passes {names}" for f, ln, names in offenders)
        + "\nOpen a connection INSIDE the worker function instead (see job_resolve_bets)."
    )


def test_there_are_to_thread_calls_to_guard():
    """Guards the guard: if to_thread vanishes or is renamed, the check above is vacuous."""
    assert _to_thread_calls(), "found no to_thread calls — has the AST matcher gone stale?"


# ---------------------------------------------------------------- the runtime behaviour
def test_a_shared_connection_really_does_fail_across_threads(tmp_path):
    """Pin the actual failure, so nobody 'simplifies' the fix away as superstition."""
    conn = db_mod.connect(tmp_path / "shared.sqlite")
    journal = Journal(conn)

    async def run_it():
        return await asyncio.to_thread(bets.resolve_due, journal)

    import sqlite3
    with pytest.raises(sqlite3.ProgrammingError, match="same thread"):
        asyncio.run(run_it())
    conn.close()


def test_a_thread_local_connection_resolves_a_due_bet(tmp_path):
    """And the fix pattern works end to end, off the event loop thread."""
    path = tmp_path / "local.sqlite"
    setup = db_mod.connect(path)
    j = Journal(setup)
    bets.register(j, kind="belief", subject="explore", claim="wakings stay healthy",
                  metric="success rate", predicted=1.0, horizon_hours=0.5,
                  resolver="waking_health")
    j.record_waking("explore", True, 0.1, 100, 50, 0)
    setup.execute("UPDATE bets SET horizon_ts = ts - 1")
    setup.commit()
    setup.close()

    def settle() -> dict[str, int]:
        conn = db_mod.connect(path)          # opened in the worker thread, as the fix does
        try:
            return bets.resolve_due(Journal(conn))
        finally:
            conn.close()

    tally = asyncio.run(asyncio.to_thread(settle))
    assert tally["resolved"] == 1, f"expected the bet to settle, got {tally}"

    check = db_mod.connect(path)
    row = check.execute("SELECT status, observed FROM bets").fetchone()
    assert row["status"] == "resolved" and row["observed"] == 1.0
    assert check.execute("SELECT COUNT(*) c FROM events WHERE kind='outcome'").fetchone()["c"] == 1
    check.close()
