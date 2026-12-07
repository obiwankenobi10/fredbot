"""Fred's daily self-critique: evidence in, one commitment out, code settles it.

Design decision, 2026-11-08: Fred should criticise itself once a day so that it keeps pushing toward
new capability. These tests pin what keeps that from becoming one more note: the critique
cites evidence built by code, ends in a commitment code can check, and only code settles
it. Everything runs against a scratch database, never the live one.
"""
from __future__ import annotations

import asyncio
import json
import subprocess
import sys
import time
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import pytest

from agent.common import paths
from agent.memory import db as db_mod
from agent.memory.episodic import Journal
from agent.selfmod import critique

HOUR = 3600.0
GOOD = {"shortfall": "A week of explore wakings ended in notes and no proposal [E2], so the owner "
                     "waited a week for nothing he could use.",
        "cause": "My waking prompt steers me to reading material, never to building.",
        "searched": "Searched for verifier-grounded agent reflection; read "
                    "https://example.org/reflexion and one repo using test feedback.",
        "growth": "new_capability",
        "today": "I cannot keep what a waking learned once it ends [E1]; it is simply lost.",
        "after": "I can write a memory record at every waking boundary, automatically.",
        "kind": "code_change", "target": "boundary-write",
        "deliverable": "A boundary-write hook in brain.py plus a test that proves it fires.",
        "due_hours": 24}


@pytest.fixture()
def conn(tmp_path, monkeypatch):
    for name in ("FINDS_DIR", "SKILL_DRAFTS_DIR", "SKILLS_ACTIVE_DIR", "LOGS_DIR"):
        folder = tmp_path / name.lower()
        folder.mkdir()
        monkeypatch.setattr(paths, name, folder)
    monkeypatch.setattr(critique, "AUDIT_DIR", tmp_path / "critiques")
    connection = db_mod.connect(tmp_path / "c.sqlite")
    yield connection
    connection.close()


def start(conn, evidence_n: int = 5, at: float | None = None) -> None:
    critique._kv_set(conn, critique.RUN_KEY, {"started": at or time.time(),
                                              "evidence_n": evidence_n})


def propose(conn, kind: str, spec: dict, at: float | None = None, aid: str = "ab12cd34",
            status: str = "pending") -> None:
    with conn:
        conn.execute("INSERT INTO approvals(id, ts, action_kind, spec, status) "
                     "VALUES (?,?,?,?,?)", (aid, at or time.time(), kind, json.dumps(spec), status))


def commitment(conn) -> dict:
    return dict(conn.execute("SELECT * FROM commitments ORDER BY id DESC").fetchone())


# ------------------------------------------------------------------ the record
def test_record_works_only_inside_a_running_critique(conn):
    with pytest.raises(critique.CritiqueError, match="only inside"):
        critique.record(conn, GOOD)
    start(conn, at=time.time() - 4 * HOUR)
    with pytest.raises(critique.CritiqueError, match="only inside"):
        critique.record(conn, GOOD)


def test_the_shortfall_must_cite_the_evidence_code_built(conn):
    start(conn, evidence_n=3)
    vague = {**GOOD, "shortfall": "I read too much and built too little this week, sadly."}
    with pytest.raises(critique.CritiqueError, match="cite the evidence"):
        critique.record(conn, vague)
    with pytest.raises(critique.CritiqueError, match=r"\[E1\] to \[E3\]"):
        critique.record(conn, {**GOOD, "shortfall": GOOD["shortfall"].replace("[E2]", "[E9]")})


def test_a_commitment_rides_in_every_waking_and_is_recorded_once(conn):
    start(conn)
    assert "recorded" in critique.record(conn, GOOD)
    row = commitment(conn)
    assert (row["kind"], row["target"], row["status"]) == ("code_change", "boundary-write", "open")
    assert row["due_ts"] - row["ts"] == pytest.approx(24 * HOUR)
    from agent.memory import context
    block = context.commitment_text(Journal(conn))
    assert "boundary-write" in block and "you cannot mark it yourself" in block
    with pytest.raises(critique.CritiqueError, match="already recorded"):
        critique.record(conn, GOOD)
    event = conn.execute("SELECT content, tags FROM events WHERE tags='self-critique'").fetchone()
    assert event["content"].startswith("Self-critique: A week of explore wakings")


def test_only_a_matching_proposal_in_time_keeps_it(conn):
    t0 = time.time()
    start(conn, at=t0)
    critique.record(conn, GOOD, now=t0)
    propose(conn, "code_change", {"slug": "something-else"}, at=t0 + 60)
    assert critique.settle(conn, now=t0 + 120) == 0 and commitment(conn)["status"] == "open"
    propose(conn, "code_change", {"slug": "boundary-write"}, at=t0 + 180, aid="cd34ef56")
    assert critique.settle(conn, now=t0 + 240) == 1
    row = commitment(conn)
    assert row["status"] == "kept" and row["evidence"] == "cd34ef56"
    assert critique.prompt_block(conn) == "", "a kept commitment leaves the prompt"


def test_no_proposal_by_the_deadline_is_a_miss_and_late_does_not_count(conn):
    t0 = time.time() - 30 * HOUR
    start(conn, at=t0)
    critique.record(conn, GOOD, now=t0)
    propose(conn, "code_change", {"slug": "boundary-write"}, at=t0 + 25 * HOUR)
    critique.settle(conn, now=t0 + 26 * HOUR)
    assert commitment(conn)["status"] == "missed"


def test_the_commitment_must_be_checkable(conn):
    start(conn)
    for bad, match in (({"target": "Bad Slug"}, "target"),
                       ({"kind": "skill_trial", "target": "no-such-draft"}, "no skill draft"),
                       ({"kind": "write_notes"}, "kind must be"),
                       ({"due_hours": 2}, "due_hours"),
                       ({"due_hours": 72}, "due_hours"),
                       ({"deliverable": "soon"}, "deliverable"),
                       ({"kind": "none"}, "only for days")):
        with pytest.raises(critique.CritiqueError, match=match):
            critique.record(conn, {**GOOD, **bad})
    (paths.SKILL_DRAFTS_DIR / "reading-tab.md").write_text("# draft", encoding="utf-8")
    critique.record(conn, {**GOOD, "kind": "skill_trial", "target": "reading-tab"})
    assert commitment(conn)["kind"] == "skill_trial"


def test_a_repair_is_not_a_commitment(conn):
    """The owner: 'self developing or improving does not mean self repairing'."""
    start(conn)
    for growth in ("repair", "", "fix"):
        with pytest.raises(critique.CritiqueError, match="is not a commitment"):
            critique.record(conn, {**GOOD, "growth": growth})
    assert conn.execute("SELECT COUNT(*) FROM commitments").fetchone()[0] == 0


def test_the_look_forward_rests_on_evidence_and_an_improvement_on_numbers(conn):
    start(conn)
    with pytest.raises(critique.CritiqueError, match="today: back it with the evidence"):
        critique.record(conn, {**GOOD, "today": "I cannot keep what a waking learned at all."})
    vague = {**GOOD, "growth": "improvement", "today": "my wakings cost a lot of tokens [E3]",
             "after": "they will cost much less than they do now"}
    with pytest.raises(critique.CritiqueError, match="measured"):
        critique.record(conn, vague)
    critique.record(conn, {**vague, "today": "explore wakings average 30k tokens [E3]",
                           "after": "under 20k tokens per explore waking"})
    row = commitment(conn)
    assert (row["growth"], row["today_state"]) == ("improvement",
                                                   "explore wakings average 30k tokens [E3]")


def test_a_new_capability_is_verified_by_what_the_proposal_adds(conn):
    t0 = time.time()
    start(conn, at=t0)
    critique.record(conn, GOOD, now=t0)
    propose(conn, "code_change", {"slug": "boundary-write",
                                  "adds": {"tools": ["write_boundary"], "modules": [],
                                           "jobs": []}}, at=t0 + 60)
    critique.settle(conn, now=t0 + 120)
    assert commitment(conn)["verified"] == "verified: adds tools write_boundary"
    with conn:  # a second one whose proposal adds nothing new
        conn.execute("INSERT INTO commitments(ts, due_ts, kind, target, deliverable, growth) "
                     "VALUES (?,?,?,?,?,?)", (t0, t0 + 9 * HOUR, "code_change", "tidy-up", "x",
                                              "new_capability"))
    propose(conn, "code_change", {"slug": "tidy-up", "adds": {"tools": [], "modules": [],
                                                              "jobs": []}}, at=t0 + 60,
            aid="11112222")
    critique.settle(conn, now=t0 + 120)
    assert commitment(conn)["verified"].startswith("claimed, not verified")
    assert "2 new capabilities (1 verified)" in critique.record_line(conn)


def test_something_already_waiting_on_owner_is_not_a_commitment(conn):
    (paths.SKILL_DRAFTS_DIR / "reading-tab.md").write_text("# draft", encoding="utf-8")
    propose(conn, "activate_skill", {"name": "reading-tab"})
    propose(conn, "code_change", {"slug": "boundary-write"}, aid="ef56ab12")
    start(conn)
    with pytest.raises(critique.CritiqueError, match="already waits"):
        critique.record(conn, {**GOOD, "kind": "skill_trial", "target": "reading-tab"})
    with pytest.raises(critique.CritiqueError, match="already waits"):
        critique.record(conn, GOOD)


def test_none_only_when_owner_is_the_bottleneck(conn):
    propose(conn, "code_change", {"slug": "one"}, aid="00000001")
    propose(conn, "code_change", {"slug": "two"}, aid="00000002")
    start(conn)
    with pytest.raises(critique.CritiqueError, match="already wait on the owner"):
        critique.record(conn, GOOD)
    out = critique.record(conn, {**GOOD, "kind": "none", "target": ""})
    assert "no new commitment" in out
    assert conn.execute("SELECT COUNT(*) FROM commitments").fetchone()[0] == 0


def test_two_open_commitments_block_a_third(conn):
    now = time.time()
    with conn:
        for slug in ("first-one", "second-one"):
            conn.execute("INSERT INTO commitments(ts, due_ts, kind, target, deliverable) "
                         "VALUES (?,?,?,?,?)", (now, now + 9 * HOUR, "code_change", slug, "x"))
    start(conn)
    with pytest.raises(critique.CritiqueError, match="already hold 2"):
        critique.record(conn, GOOD)


# ------------------------------------------------------------------ evidence and summary
def test_the_evidence_pack_comes_from_records_not_memory(conn):
    now = time.time()
    with conn:
        conn.execute("INSERT INTO events(ts, kind, content, provenance, tags) VALUES (?,?,?,?,?)",
                     (now - HOUR, "exchange", "the owner: I am giving you write access. | Me: Good, "
                      "but I don't have a mechanism to accept that through my own tools. More.",
                      "user-said", "chat"))
        conn.execute("INSERT INTO wakings(ts, purpose, ok, input_tokens, output_tokens) "
                     "VALUES (?,?,?,?,?)", (now - HOUR, "explore", 1, 30000, 2000))
    propose(conn, "send_x_post", {"text": "x"}, at=now - 2 * HOUR, status="expired")
    old = time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(now - 9 * 86400))
    new = time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(now - HOUR))
    (paths.LOGS_DIR / "agent.log").write_text(
        f"{old},1 WARNING companion.gate: gate DENY mcp__companion__update_goals input_keys=[]\n"
        f"{new},2 WARNING companion.gate: gate DENY mcp__companion__write_file input_keys=[]\n",
        encoding="utf-8")
    (paths.SKILL_DRAFTS_DIR / "reading-tab.md").write_text("# draft", encoding="utf-8")
    with conn:
        conn.execute("INSERT INTO ideas(ts, idea, score) VALUES (?,?,?)",
                     (now, "Watch the owner's study runs and explain each new result", 0.8))
    items = critique.evidence(conn)
    joined = "\n".join(items)
    assert all("\n" not in item for item in items)
    assert items[0].startswith("What the owner wrote to you"), "the look forward starts from him"
    assert items[1].startswith("Things you told the owner you could not do")
    assert "first self-critique" in joined
    assert "I don't have a mechanism to accept that" in joined
    assert "write_file x1" in joined and "update_goals" not in joined, "7 days only"
    assert "send_x_post expired x1" in joined and "no answer from him" in joined
    assert "explore 1" in joined and "drafts not activated (reading-tab)" in joined
    assert "I am giving you write access" in joined
    assert "(0.80) Watch the owner's study runs" in joined


def test_the_evidence_shows_where_owners_own_work_is_going(conn, tmp_path, monkeypatch):
    repo = tmp_path / "system"
    repo.mkdir()
    for args in (["init", "-q", "-b", "main"],):
        subprocess.run(["git", *args], cwd=repo, check=True, capture_output=True)
    for msg in ("RCI_GUARD: slice A", "RCI_GUARD: slice B", "KB: dedupe"):
        (repo / "f.txt").write_text(msg, encoding="utf-8")
        subprocess.run(["git", "add", "-A"], cwd=repo, check=True, capture_output=True)
        subprocess.run(["git", "-c", "user.name=t", "-c", "user.email=t@t", "commit", "-q",
                        "-m", msg], cwd=repo, check=True, capture_output=True)
    monkeypatch.setattr(paths, "WORK_ROOT", repo)
    joined = "\n".join(critique.evidence(conn))
    assert "What the owner built in the last 7 days (3 WORK commits): RCI_GUARD x2, KB x1" in joined


def test_owner_gets_a_summary_built_from_the_record(conn):
    start(conn)
    critique.record(conn, GOOD)
    rec = critique._kv_get(conn, critique.RUN_KEY)["recorded"]
    msg = critique.compose(conn, rec, since=0)
    assert msg.startswith("🪞 Daily self-critique") and "[E2]" not in msg and "[E1]" not in msg
    assert "Commits to (new capability): code_change 'boundary-write' by" in msg
    assert "Today: I cannot keep what a waking learned" in msg
    assert "After: I can write a memory record at every waking boundary" in msg
    assert ("growth commitments 14d: 0 new capabilities (0 verified) · 0 improvements · "
            "0 missed · 1 open") in msg


# ------------------------------------------------------------------ the daily run
class FakeBrain:
    """Stands in for the model: optionally calls record_critique, as Fred would."""

    def __init__(self, conn, args: dict | None) -> None:
        self.conn, self.args, self.prompt, self.kw = conn, args, "", {}

    async def waking(self, prompt: str, **kw):
        self.prompt, self.kw = prompt, kw
        if self.args:
            critique.record(self.conn, self.args)
        return SimpleNamespace(ok=True, text="DONE", cost_usd=0.0, usage={}, denied_tools=0,
                               error=None)


def run_daily(conn, monkeypatch, args: dict | None) -> tuple[str | None, FakeBrain]:
    monkeypatch.setattr(critique.context, "build_system_prompt", lambda cfg, **kw: "WORK")
    brain = FakeBrain(conn, args)
    msg = asyncio.run(critique.daily_critique(brain, Journal(conn), SimpleNamespace(), None))
    return msg, brain


def test_the_daily_run_end_to_end(conn, monkeypatch):
    msg, brain = run_daily(conn, monkeypatch, GOOD)
    assert "[E1]" in brain.prompt and "the owner did not write to you" in brain.prompt
    assert brain.kw["purpose"] == "self-critique"
    assert "mcp__companion__record_critique" in brain.kw["gate"].allowlist
    assert "mcp__companion__stage_code_change" not in brain.kw["gate"].allowlist, "decide, not do"
    assert "searxng" in brain.kw["mcp_servers"]
    assert msg.startswith("🪞 Daily self-critique") and "boundary-write" in msg
    assert critique._kv_get(conn, critique.RUN_KEY) is None, "the run is closed"
    with pytest.raises(critique.CritiqueError, match="only inside"):
        critique.record(conn, GOOD)
    audit = next(critique.AUDIT_DIR.glob("*.md")).read_text(encoding="utf-8")
    assert "[E1]" in audit and "boundary-write" in audit
    assert conn.execute("SELECT COUNT(*) FROM wakings WHERE purpose='self-critique'"
                        ).fetchone()[0] == 1


class RunsOutBrain:
    """Spends every step searching, as Fred did in 8 of 13 runs; records only when it is
    given the recording turn (if `late` is set)."""

    def __init__(self, conn, late: dict | None) -> None:
        self.conn, self.late, self.calls = conn, late, []

    async def waking(self, prompt: str, **kw):
        self.calls.append((prompt, kw))
        if kw.get("resume_session") and self.late:
            critique.record(self.conn, self.late)
        return SimpleNamespace(ok=True, text="", cost_usd=0.1, usage={"num_turns": 13},
                               denied_tools=0, error=None, session_id="sess-1")


def test_a_critique_that_ran_out_of_steps_gets_one_recording_turn(conn, monkeypatch):
    monkeypatch.setattr(critique.context, "build_system_prompt", lambda cfg, **kw: "WORK")
    brain = RunsOutBrain(conn, GOOD)
    msg = asyncio.run(critique.daily_critique(brain, Journal(conn), SimpleNamespace(), None))
    assert msg.startswith("🪞 Daily self-critique") and "boundary-write" in msg
    (first, kw1), (second, kw2) = brain.calls
    assert kw1["purpose"] == "self-critique" and "resume_session" not in kw1
    assert kw2["purpose"] == "self-critique-record" and kw2["resume_session"] == "sess-1"
    assert kw2["gate"].allowlist == frozenset({"mcp__companion__record_critique"}), \
        "every other tool is closed in the recording turn"
    assert kw2["system_prompt"] == kw1["system_prompt"] and kw2["mcp_servers"] == kw1["mcp_servers"]
    assert "record_critique" in second and "used up" in second
    assert critique._kv_get(conn, critique.RUN_KEY) is None, "the run is closed afterwards"
    rows = dict(conn.execute("SELECT purpose, COUNT(*) FROM wakings GROUP BY purpose").fetchall())
    assert rows == {"self-critique": 1, "self-critique-record": 1}


def test_a_critique_still_unrecorded_after_that_is_reported(conn, monkeypatch):
    monkeypatch.setattr(critique.context, "build_system_prompt", lambda cfg, **kw: "WORK")
    brain = RunsOutBrain(conn, None)
    msg = asyncio.run(critique.daily_critique(brain, Journal(conn), SimpleNamespace(), None))
    assert len(brain.calls) == 2 and "recorded nothing" in msg
    assert conn.execute("SELECT COUNT(*) FROM events WHERE tags='self-critique,skipped'"
                        ).fetchone()[0] == 1


def test_a_recorded_critique_needs_no_second_turn(conn, monkeypatch):
    monkeypatch.setattr(critique.context, "build_system_prompt", lambda cfg, **kw: "WORK")

    class Records(RunsOutBrain):
        async def waking(self, prompt: str, **kw):
            critique.record(self.conn, self.late)
            return await super().waking(prompt, **{k: v for k, v in kw.items()
                                                   if k != "resume_session"})

    brain = Records(conn, GOOD)
    asyncio.run(critique.daily_critique(brain, Journal(conn), SimpleNamespace(), None))
    assert len(brain.calls) == 1


def test_a_skipped_critique_is_reported_not_hidden(conn, monkeypatch):
    msg, _ = run_daily(conn, monkeypatch, None)
    assert "recorded nothing" in msg
    assert conn.execute("SELECT COUNT(*) FROM events WHERE tags='self-critique,skipped'"
                        ).fetchone()[0] == 1


def test_the_next_summary_reports_what_settled_since(conn, monkeypatch):
    msg, _ = run_daily(conn, monkeypatch, GOOD)
    propose(conn, "code_change", {"slug": "boundary-write"})
    critique.settle(conn)
    second = {**GOOD, "target": "next-step", "shortfall": GOOD["shortfall"].replace("[E2]", "[E1]")}
    msg, _ = run_daily(conn, monkeypatch, second)
    assert ("✅ kept: new capability via code_change 'boundary-write' (proposal ab12cd34; "
            "claimed, not verified") in msg
    assert "1 new capability (0 verified) · 0 improvements · 0 missed · 1 open" in msg


# ------------------------------------------------------------------ wiring
def test_runtime_schedules_settles_and_reports_it():
    # That the critique is a daily job no yield puts off, and that the hourly
    # housekeeping settles commitments, is run in tests/test_executors_and_jobs.py.
    src = (ROOT / "agent" / "runtime.py").read_text(encoding="utf-8")
    assert "critique_mod.record_line(journal.conn)" in src          # the /status line
    assert "jobs.register()" in src


def test_record_critique_reaches_only_the_critique_waking():
    from agent.core.attention import FREE_TOOLS
    from agent.core.companion_tools import CHAT_TOOL_NAMES, CRITIQUE_TOOL_NAMES
    assert CRITIQUE_TOOL_NAMES <= critique.CRITIQUE_TOOLS
    assert not CRITIQUE_TOOL_NAMES & (FREE_TOOLS | CHAT_TOOL_NAMES)
    src = (ROOT / "agent" / "memory" / "context.py").read_text(encoding="utf-8")
    assert "commitment_text(journal)" in src.split("def build_system_prompt", 1)[1]
    drives = (ROOT / "agent" / "core" / "drives.py").read_text(encoding="utf-8")
    assert "'self-critique'" in drives, "the critique counts as reflecting"
