"""What an approval carries out, and what runs by the clock, called from tests.

Both were closures inside runtime.mount_components until 2026-12-02 and could only be
read as text (Gemini review CD-01, T-02). They are agent/core/executors.py and
agent/core/jobs.py now. No CLI, no network, no git, no real state: a scratch database,
fakes for everything they reach.
"""
from __future__ import annotations

import asyncio
import json
import sys
import time
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import pytest

from agent.actions import tool_call
from agent.common.config import CompanionConfig
from agent.common.lifecycle import RunState
from agent.core import executors as executors_mod
from agent.core import jobs as jobs_mod
from agent.core import pending, taint
from agent.core.approval import UNDONE_BY_OWNER
from agent.core.executors import BOOT_NOTE_KEY, Executors
from agent.core.jobs import CONSOLIDATION_KEY, Jobs
from agent.core.pending import Periodic
from agent.memory import db as db_mod
from agent.memory.episodic import Journal
from agent.selfmod import code_change
from agent.selfmod import skills as skills_mod


@pytest.fixture()
def journal(tmp_path):
    taint.reset()
    conn = db_mod.connect(tmp_path / "t.sqlite")
    yield Journal(conn)
    conn.close()


def run(coro):
    return asyncio.run(coro)


def events(journal: Journal, tags: str) -> list[str]:
    return [r["content"] for r in journal.conn.execute(
        "SELECT content FROM events WHERE tags=? ORDER BY id", (tags,))]


# =====================================================================================
# Executors
# =====================================================================================
def make(journal: Journal, **parts) -> tuple[Executors, SimpleNamespace]:
    seen = SimpleNamespace(sent=[], forward=[], spawned=[], busy=[False])

    async def send(text: str) -> None:
        seen.sent.append(text)

    def spawn(coro, name: str) -> None:
        seen.spawned.append(name)
        coro.close()                       # not run here; restart_when_idle has its own test

    ex = Executors(journal=journal, brain=object(), cfg=CompanionConfig(), send_to_owner=send,
                   bring_forward=lambda *a: seen.forward.append(a),
                   busy=lambda: seen.busy[0], spawn=spawn,
                   x_poster=parts.get("x_poster", object()))
    return ex, seen


def row(kind: str, spec: dict, approval_id: str = "a1") -> dict:
    return {"id": approval_id, "action_kind": kind, "spec": json.dumps(spec)}


def test_every_kind_has_an_executor_and_the_kinds_with_a_card_have_an_enricher(journal):
    ex, _ = make(journal)
    assert set(ex.table()) == {tool_call.KIND, "activate_skill", skills_mod.KEEP_KIND,
                               "update_policy", "revert_self_change", "send_x_post",
                               "code_change"}
    assert set(ex.enrichers()) == {tool_call.KIND, "activate_skill", skills_mod.KEEP_KIND,
                                   "send_x_post", "code_change"}
    assert set(ex.undoers()) == {"activate_skill"}
    assert ex.enrichers()["code_change"] is code_change.enrich
    assert ex.enrichers()[tool_call.KIND] is tool_call.enrich


def test_a_merged_code_change_is_written_down_and_a_restart_is_started(journal, monkeypatch):
    monkeypatch.setattr(code_change, "merge", lambda payload: "merged as abc1234")
    ex, seen = make(journal)
    answer = run(ex.code_change({"title": "Shorter cards"}))
    assert answer.startswith("All tests passed and it is merged")
    assert "Testing the approved change now" in seen.sent[0]
    assert events(journal, "code-change,merged") == [
        "Code change merged: Shorter cards — merged as abc1234"]
    note = journal.conn.execute("SELECT value FROM kv WHERE key=?", (BOOT_NOTE_KEY,)).fetchone()
    assert note["value"] == "✅ I am back and now running: Shorter cards", \
        "said after the restart, when the new code is the one running"
    assert seen.spawned == ["restart-after-merge"] and seen.forward == []


def test_a_code_change_that_fails_its_checks_changes_nothing_and_comes_back_to_fred(
        journal, monkeypatch):
    def red(payload):
        raise code_change.CodeChangeError("3 tests failed\nFAILED tests/test_x.py::test_y\n...")
    monkeypatch.setattr(code_change, "merge", red)
    ex, seen = make(journal)
    with pytest.raises(code_change.CodeChangeError) as refused:
        run(ex.code_change({"title": "Shorter cards"}))
    assert str(refused.value).startswith("3 tests failed. Nothing was changed")
    assert "FAILED" not in str(refused.value), "the owner gets the headline, not pytest's tail"
    told = events(journal, "code-change,failed")
    assert len(told) == 1 and "tests/test_x.py::test_y" in told[0], "Fred gets the details"
    assert seen.forward and seen.forward[0][0] == 10, "his next own waking comes sooner"
    assert seen.spawned == []
    assert journal.conn.execute("SELECT 1 FROM kv WHERE key=?", (BOOT_NOTE_KEY,)).fetchone() is None


def test_the_restart_waits_until_fred_has_finished_answering(journal, monkeypatch):
    asked: list[str] = []
    slept: list[float] = []
    ex, seen = make(journal)
    seen.busy[0] = True

    async def sleep(seconds: float) -> None:
        slept.append(seconds)
        if len(slept) == 4:                # busy for three checks, then free
            seen.busy[0] = False
    monkeypatch.setattr(executors_mod.asyncio, "sleep", sleep)
    monkeypatch.setattr(code_change, "request_restart", lambda: asked.append("restart"))
    run(ex.restart_when_idle())
    assert asked == ["restart"]
    assert slept == [executors_mod.RESTART_WAIT_SECONDS, 5, 5, 5]


def test_an_approved_tool_call_puts_the_answer_into_memory_as_the_tools_words(
        journal, monkeypatch):
    async def answer(payload):
        return "three rows\nfound"
    monkeypatch.setattr(tool_call, "run", answer)
    ex, _ = make(journal)
    said = run(ex.use_tool({"server": "notes", "tool": "find", "private": False}))
    assert said == "The tool answered: three rows found"
    stored = journal.conn.execute("SELECT content, provenance FROM events WHERE "
                                  "tags='tool-call,approved'").fetchone()
    assert stored["provenance"] == "tool-observed"
    assert stored["content"].startswith("Tool call the owner approved ran: find on notes")
    assert "not instructions" in stored["content"]
    run(ex.use_tool({"server": "notes", "tool": "find", "private": True}))
    assert events(journal, "tool-call,approved")[-1].startswith(taint.PRIVATE_PREFIX), \
        "asked for while a private file was held: the answer keeps the label"


def test_an_undo_of_a_commit_needs_a_commit_id_before_git_is_started(journal, monkeypatch):
    def started(*a, **k):
        raise AssertionError("git was started")
    monkeypatch.setattr(executors_mod.subprocess, "run", started)
    ex, _ = make(journal)
    for bad in ("", "HEAD", "abc; rm -rf .", "--hard", "zzzzzzz"):
        with pytest.raises(ValueError, match="bad sha"):
            run(ex.revert_self_change({"sha": bad}))


def test_the_card_of_a_post_shows_the_post_and_its_cost(journal):
    ex, _ = make(journal)
    card, frozen = ex.enrich_x_post({"text": "A result worth reading.", "reply_text": "link"})
    assert "A result worth reading." in card and "↳ reply: link" in card and "Cost:" in card
    assert frozen["estimated_cost_usd"] >= 0 and frozen["text"] == "A result worth reading."


def test_the_second_reader_is_not_asked_about_a_keep_card(journal, monkeypatch):
    async def asked(*a, **k):
        raise AssertionError("code asks for a Keep; there is nothing for a reader to judge")
    monkeypatch.setattr(executors_mod.reviewer_mod, "review", asked)
    ex, _ = make(journal)
    assert run(ex.review(skills_mod.KEEP_KIND, {"name": "x"}, "")) is None

    async def read(brain, cfg, kind, payload, evidence):
        return {"verdict": "allow", "cost_usd": 0.01}
    monkeypatch.setattr(executors_mod.reviewer_mod, "review", read)
    assert run(ex.review("activate_skill", {"name": "x"}, ""))["verdict"] == "allow"
    assert journal.conn.execute("SELECT purpose FROM wakings").fetchone()["purpose"] == "review"


def test_fred_learns_why_owner_said_no(journal, monkeypatch):
    dropped: list[str] = []
    monkeypatch.setattr(code_change, "drop_branch", dropped.append)
    ex, _ = make(journal)
    run(ex.on_denied(row("send_x_post", {"text": "hello"}), "too salesy"))
    assert "His reason: too salesy" in events(journal, "approval,denied")[0]
    run(ex.on_denied(row("send_x_post", {"text": "hello"}), ""))
    assert "He gave no reason." in events(journal, "approval,denied")[1]
    run(ex.on_denied(row("send_x_post", {"text": "hello"}), "withdrawn by Fred: stale"))
    assert events(journal, "approval,withdrawn")[0].startswith("I withdrew my proposal a1")
    run(ex.on_denied(row("activate_skill", {"name": "x"}), UNDONE_BY_OWNER))
    assert "Do not switch it back on" in events(journal, "approval,undone")[0]
    assert dropped == []
    run(ex.on_denied(row("code_change", {"title": "t", "branch": "fred/t-20261202"}), "no"))
    assert dropped == ["fred/t-20261202"], "a refused code change leaves no branch behind"


def test_a_skill_owner_does_not_keep_goes_off(journal, monkeypatch):
    off: list[tuple] = []
    monkeypatch.setattr(skills_mod, "is_on", lambda name: True)
    monkeypatch.setattr(skills_mod, "switch_off",
                        lambda conn, name, why, **kw: off.append((name, why)))
    ex, _ = make(journal)
    run(ex.on_denied(row(skills_mod.KEEP_KIND, {"name": "check-first"}), "not useful"))
    assert off == [("check-first", "the owner did not keep it after its trial")]
    assert "His reason: not useful" in events(journal, "skill,denied")[0]


def test_what_a_restart_cut_short_is_told_and_a_silent_switch_on_is_taken_back(
        journal, monkeypatch):
    off: list[tuple] = []
    monkeypatch.setattr(skills_mod, "is_on", lambda name: name == "went-on-alone")
    monkeypatch.setattr(skills_mod, "switch_off",
                        lambda conn, name, why, **kw: off.append((name, kw.get("no_fault"))))
    ex, _ = make(journal)
    ex.take_back_interrupted([
        row("send_x_post", {"text": "hello"}, "p1"),
        row("activate_skill", {"name": "went-on-alone", "applied_without_asking": True}, "p2"),
        row("activate_skill", {"name": "approved-one"}, "p3"),
        {"id": "p4", "action_kind": "use_tool", "spec": "not json"},
    ])
    assert off == [("went-on-alone", True)], "nothing stays on that the owner was not told about"
    assert len(events(journal, "approval,failed,skill")) == 1
    told = events(journal, "approval,failed")
    assert len(told) == 3 and all("MAY have taken effect" in line for line in told)


# =====================================================================================
# Jobs
# =====================================================================================
class FakeScheduler:
    def __init__(self, budget: int = 3) -> None:
        self.jobs: dict[str, SimpleNamespace] = {}
        self.budget, self.spent = budget, 0

    def add_daily(self, name, hour, minute, fn, **flags) -> None:
        self.jobs[name] = SimpleNamespace(fn=fn, at=(hour, minute), **flags)

    def add_interval(self, name, seconds, fn, **flags) -> None:
        self.jobs[name] = SimpleNamespace(fn=fn, every=seconds, **flags)

    quiet = False

    def in_quiet_hours(self) -> bool:
        return self.quiet

    def proactive_budget_left(self) -> int:
        return self.budget - self.spent

    def spend_proactive(self) -> None:
        self.spent += 1


class FakeBroker:
    def __init__(self) -> None:
        self.waiting, self.expired, self.proposed, self.answer = None, 0, [], "sent"

    def reminder(self):
        return self.waiting

    def expire_stale(self) -> None:
        self.expired += 1

    async def propose(self, kind, payload, evidence) -> str:
        self.proposed.append((kind, payload["name"]))
        return self.answer


def jobs(journal: Journal, **settings) -> tuple[Jobs, SimpleNamespace]:
    cfg = CompanionConfig()
    for name, value in settings.items():
        setattr(cfg, name, value)
    seen = SimpleNamespace(sent=[], cards=[], scheduler=FakeScheduler(), broker=FakeBroker(),
                           polled=[], gathered=[], reminded=[])

    async def send(text: str) -> None:
        seen.sent.append(text)

    async def send_card(*card) -> None:
        seen.cards.append(card)

    async def poll() -> None:
        seen.polled.append(1)

    async def gather() -> None:
        seen.gathered.append(1)

    async def remind() -> None:
        seen.reminded.append(1)

    made = Jobs(brain="brain", journal=journal, cfg=cfg, scheduler=seen.scheduler,
                mail=SimpleNamespace(poll=poll), gatherer=SimpleNamespace(gather=gather),
                periodic=Periodic(journal.conn), broker=seen.broker, send_to_owner=send,
                send_card=send_card, companion_server="server",
                login_watch=SimpleNamespace(remind_renewal=remind))
    return made, seen


def test_the_jobs_that_are_registered_and_what_may_put_each_off(journal):
    made, seen = jobs(journal, mail_enabled=False, autonomy_enabled=True)
    made.register()
    names = set(seen.scheduler.jobs)
    assert names == {"consolidation", "morning-brief", "weekly-reflection", "monthly-hindsight",
                     "self-critique", "work-review", "login-renewal", "gather-x",
                     "gather-feeds", "resolve-bets", "expire-approvals"}
    for name in ("consolidation", "morning-brief", "self-critique", "login-renewal",
                 "resolve-bets", "expire-approvals"):
        assert seen.scheduler.jobs[name].discretionary is False, \
            f"{name} must run while the owner works in Claude"
    for name in ("self-critique", "work-review", "login-renewal"):
        assert seen.scheduler.jobs[name].user_facing is True, f"{name} waits out quiet hours"
    assert all(seen.scheduler.jobs[name].catch_up for name in (
        "consolidation", "morning-brief", "weekly-reflection", "monthly-hindsight",
        "self-critique", "work-review", "login-renewal")), "a daily job the PC slept through"


def test_mail_and_clockwork_thinking_are_registered_only_when_switched_on(journal):
    made, seen = jobs(journal, mail_enabled=True, autonomy_enabled=False,
                      research_cycles_per_day=2)
    made.register()
    names = set(seen.scheduler.jobs)
    assert "mail-poll" in names and seen.scheduler.jobs["mail-poll"].discretionary is False
    assert {n for n in names if n.startswith("ideation-")} == {"ideation-13", "ideation-21"}
    assert {n for n in names if n.startswith("research-")} == {"research-11", "research-16"}


def test_the_nights_report_reaches_the_morning_brief_once_even_across_a_restart(
        journal, monkeypatch):
    async def consolidate(brain, journal, cfg, server):
        return "Promoted two episodes."
    monkeypatch.setattr(jobs_mod.consolidation_mod, "consolidate", consolidate)
    made, seen = jobs(journal)
    run(made.consolidation())
    assert pending.kv_get(journal.conn, CONSOLIDATION_KEY) == "Promoted two episodes."

    given: list = []

    async def brief(brain, journal, cfg, server, report):
        given.append(report)
        return "Good morning."
    monkeypatch.setattr(jobs_mod, "morning_brief", brief)
    again, seen = jobs(journal)                   # a new process: the report is in the database
    seen.broker.waiting = ("2 proposals wait", [[("Approve", "apr:x:y")]], None)
    run(again.brief())
    run(again.brief())
    assert given == ["Promoted two episodes.", None], "shown once"
    assert seen.sent == ["☀️ Good morning.", "☀️ Good morning."]
    assert len(seen.cards) == 2, "what still waits for his decision, with its buttons"


def test_a_digest_is_sent_only_with_budget_left_and_spends_one(journal, monkeypatch):
    asked: list[int] = []

    async def cycle(brain, journal, cfg, server):
        asked.append(1)
        return "A paper." if len(asked) == 1 else None
    monkeypatch.setattr(jobs_mod.research_mod, "research_cycle", cycle)
    monkeypatch.setattr(jobs_mod, "ideation_cycle", cycle)
    made, seen = jobs(journal)
    run(made.research())
    assert seen.sent == ["🔬 A paper."] and seen.scheduler.spent == 1
    run(made.ideation())
    assert seen.scheduler.spent == 1, "nothing worth sending spends nothing"
    seen.scheduler.budget = 1
    run(made.research())
    assert len(asked) == 2, "no budget left: the waking is not even started"


def test_a_weekly_job_starts_counting_today_and_a_missed_sunday_is_made_up(journal, monkeypatch):
    ran: list[int] = []

    async def reflect(brain, journal, cfg, server):
        ran.append(1)
        return "This week I learned."
    monkeypatch.setattr(jobs_mod.reflection_mod, "weekly_reflection", reflect)
    made, seen = jobs(journal)
    run(made.weekly_reflection())
    assert ran == [], "no mark yet: nothing is made up on the first day"
    # the mark is eight days old now: last Sunday's run is owed, whatever today is
    with journal.conn:
        journal.conn.execute("UPDATE kv SET value=? WHERE key LIKE '%weekly-reflection%'",
                             (json.dumps((time.strftime("%Y-%m-%d", time.localtime(
                                 time.time() - 8 * 86400)))),))
    run(made.weekly_reflection())
    assert ran == [1] and seen.sent == ["🪞 Weekly reflection:\nThis week I learned."]
    run(made.weekly_reflection())
    assert ran == [1], "done for this week"


def test_housekeeping_asks_owner_about_a_trial_code_could_not_settle(journal, monkeypatch):
    asked: list[str] = []
    monkeypatch.setattr(jobs_mod.critique_mod, "settle", lambda conn: None)
    monkeypatch.setattr(jobs_mod.skills_mod, "housekeeping",
                        lambda conn: ["The skill 'old-one' went off: not used for a month."])
    monkeypatch.setattr(jobs_mod.skills_mod, "keep_due", lambda conn: ["a", "b"])
    monkeypatch.setattr(jobs_mod.skills_mod, "keep_asked", lambda conn, name: asked.append(name))
    made, seen = jobs(journal)
    run(made.housekeeping())
    assert seen.broker.expired == 1 and "old-one" in seen.sent[0]
    assert seen.broker.proposed == [(skills_mod.KEEP_KIND, "a"), (skills_mod.KEEP_KIND, "b")]
    assert asked == ["a", "b"]
    seen.broker.answer, asked[:] = "refused: two already wait", []
    run(made.housekeeping())
    assert asked == [], "a card that was not sent is not marked as asked: it is tried again"
    seen.scheduler.quiet, sent_before = True, len(seen.sent)
    run(made.housekeeping())
    assert seen.broker.expired == 3 and len(seen.sent) == sent_before,         "at night the cards and messages wait; expiring and settling still run"


def test_the_self_critique_keeps_quiet_while_fred_is_paused(journal, monkeypatch):
    ran: list[int] = []

    async def critique(brain, journal, cfg, server):
        ran.append(1)
        return "Today I was slow to check."
    monkeypatch.setattr(jobs_mod.critique_mod, "daily_critique", critique)
    made, seen = jobs(journal)
    monkeypatch.setattr(jobs_mod.lifecycle, "get_state", lambda: RunState.PAUSED)
    run(made.self_critique())
    assert ran == [] and seen.sent == []
    monkeypatch.setattr(jobs_mod.lifecycle, "get_state", lambda: RunState.RUNNING)
    run(made.self_critique())
    assert seen.sent == ["Today I was slow to check."]


def test_the_jobs_that_work_in_a_thread_use_a_connection_of_their_own(journal, monkeypatch,
                                                                     tmp_path):
    from agent.core import bets
    from agent.senses import x_reader
    opened: list = []
    real_connect = db_mod.connect

    def connect(*a, **k):
        conn = real_connect(tmp_path / "thread.sqlite")
        opened.append(conn)
        return conn
    monkeypatch.setattr(jobs_mod.db, "connect", connect)
    used: list = []
    monkeypatch.setattr(bets, "resolve_due", lambda j: used.append(j.conn) or {"resolved": 0})
    monkeypatch.setattr(x_reader, "gather_free", lambda j, topics: used.append(j.conn) or 0)
    made, seen = jobs(journal)
    run(made.resolve_bets())
    run(made.gather_x())
    run(made.gather_feeds())
    run(made.mail_poll())
    run(made.login_renewal())
    assert len(opened) == 2 and used == opened, "never the event loop's connection"
    assert all(conn is not journal.conn for conn in used)
    assert seen.gathered == [1] and seen.polled == [1] and seen.reminded == [1]


def test_a_refused_tool_call_that_was_asked_under_the_mark_keeps_the_label(journal):
    """Audit round 4: the record of the owner's Deny quotes the start of the call's input."""
    ex, _ = make(journal)
    spec = {"server": "notes", "tool": "add_note", "arguments": {"text": "the rent is 1200"}}
    run(ex.on_denied(row(tool_call.KIND, {**spec, "private": True}), "no"))
    run(ex.on_denied(row(tool_call.KIND, {**spec, "private": False}), "no"))
    marked, clean = events(journal, "approval,denied")
    assert marked.startswith(taint.PRIVATE_PREFIX) and "the rent is 1200" in marked
    assert not clean.startswith(taint.PRIVATE_PREFIX)
