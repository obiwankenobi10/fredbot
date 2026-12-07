"""Wiring faults (Gemini review C-07, C-09, C-14, P-12, part of P-05; roadmap step 5).

Each was a place where two parts of Fred disagreed about the same thing: which servers a
chat has, who started a waking, whether a card reached the owner, what a waking is told.
Behaviour only.
"""
from __future__ import annotations

import asyncio
import sqlite3
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pytest

from agent.common.config import CompanionConfig
from agent.core import capabilities
from agent.core.approval import Broker, Gate
from agent.core.brain import WakingResult
from agent.core.drives import compute_energy
from agent.memory import context, db as db_mod
from agent.memory.episodic import Journal
from agent.senses import ideation, research, work_review


@pytest.fixture()
def journal(tmp_path):
    conn = db_mod.connect(tmp_path / "w.sqlite")
    yield Journal(conn)
    conn.close()


# ------------------------------------------------------------ C-07: attached = known
@pytest.fixture()
def servers(monkeypatch):
    specs = {name: {"command": "x", "args": []} for name in
             ("searxng", "book-reader-mcp", "github", "sqlite-mcp")}
    monkeypatch.setattr(capabilities, "load_server_specs", lambda: dict(specs))
    monkeypatch.setattr(capabilities, "turn_cost", lambda name: 1_000)
    return specs


def test_a_chat_message_attaches_what_the_gate_knows(servers):
    routed = capabilities.route_chat("look at the pull request on github")
    assert "github" in routed
    # what is attached and what the gate treats as attached are the same set
    gate = Gate(read_only_servers=frozenset(routed))
    answer = asyncio.run(gate.can_use_tool("mcp__github__list_commits", {}, None))
    assert type(answer).__name__ == "PermissionResultAllow"


def test_a_server_fred_asked_for_is_still_honoured(servers):
    assert "sqlite-mcp" in capabilities.route_chat("hello", requested=["sqlite-mcp"])


# ------------------------------------------------------------ C-09: who started a waking
def test_follow_up_turns_of_a_chat_are_not_charged_to_fred(journal):
    cfg = CompanionConfig(daily_token_energy=1_000_000)
    for purpose in ("chat", "chat-tools", "chat-check"):
        journal.record_waking(purpose, True, 1.0, 300_000, 5_000, 0)
    journal.record_waking("explore", True, 0.1, 40_000, 2_000, 0)
    assert compute_energy(journal, cfg).spent == 42_000


def test_a_new_kind_of_waking_owner_started_is_not_charged_either(journal):
    """The flag comes from Brain's result, so a new purpose name needs no list entry."""
    cfg = CompanionConfig(daily_token_energy=1_000_000)
    journal.record_waking("chat-something-new", True, 1.0, 500_000, 0, 0, user_initiated=True)
    journal.record_waking("self-wakeup-tools", True, 0.1, 7_000, 0, 0, user_initiated=False)
    assert compute_energy(journal, cfg).spent == 7_000


def test_reading_follows_its_own_setting(journal):
    journal.record_waking("reading", True, 0.1, 90_000, 0, 0)
    assert compute_energy(journal, CompanionConfig(free_book_reading=True)).spent == 0
    assert compute_energy(journal, CompanionConfig(free_book_reading=False)).spent == 90_000


def test_an_older_database_gets_the_flag_from_the_purpose_names(tmp_path):
    path = tmp_path / "old.sqlite"
    old = sqlite3.connect(path)
    old.execute("CREATE TABLE wakings (id INTEGER PRIMARY KEY, ts REAL NOT NULL, purpose TEXT "
                "NOT NULL, ok INTEGER NOT NULL, cost_usd REAL, input_tokens INTEGER, "
                "output_tokens INTEGER, denied_tools INTEGER DEFAULT 0, error TEXT)")
    for purpose in ("chat", "chat-tools", "chat-check", "explore", "reading"):
        old.execute("INSERT INTO wakings(ts, purpose, ok, input_tokens, output_tokens) "
                    "VALUES (?,?,1,100,0)", (time.time(), purpose))
    old.commit()
    old.close()
    conn = db_mod.connect(path)
    try:
        flags = {r["purpose"]: r["user_initiated"]
                 for r in conn.execute("SELECT purpose, user_initiated FROM wakings")}
        assert flags == {"chat": 1, "chat-tools": 1, "chat-check": 1, "explore": 0, "reading": 0}
        assert compute_energy(Journal(conn), CompanionConfig()).spent == 100      # explore only
    finally:
        conn.close()


def test_the_brain_says_on_its_result_who_started_the_waking(monkeypatch, tmp_path):
    import claude_agent_sdk

    import test_brain_state as fake
    from agent.core import brain as brain_mod
    monkeypatch.delenv("CLAUDE_CODE_BYPASS_ALL_PERMISSIONS", raising=False)
    monkeypatch.setattr(brain_mod, "WAKING_COUNT_FILE", tmp_path / "count.json")
    monkeypatch.setattr(brain_mod, "THREAD_FILE", tmp_path / "thread.json")
    monkeypatch.setattr(brain_mod, "_own_login", lambda: {})
    monkeypatch.setattr(claude_agent_sdk, "ClaudeSDKClient", fake.FakeClient)
    fake.FakeClient.queue, fake.FakeClient.opened = [fake.Session(), fake.Session()], []
    brain = brain_mod.Brain(CompanionConfig())
    chat = asyncio.run(fake.wake(brain, "chat-tools", user_initiated=True))
    own = asyncio.run(fake.wake(brain, "explore"))
    assert chat.user_initiated is True and own.user_initiated is False


# ------------------------------------------------------------ C-14: a card that did not arrive
def _broker(conn, send) -> Broker:
    async def execute(payload):
        return "done"
    return Broker(conn, send, {"update_policy": execute, "send_x_post": execute})


def test_a_card_that_could_not_be_sent_is_not_reported_as_requested(journal):
    async def unreachable(text, buttons, approval_id=None):
        return False

    out = asyncio.run(_broker(journal.conn, unreachable).propose(
        "update_policy", {"content": "new rules"}, "because"))
    assert out.startswith("NOT delivered") and "approval requested" not in out
    assert "morning brief" in out
    row = journal.conn.execute("SELECT status FROM approvals").fetchone()
    assert row["status"] == "pending"            # kept: it is in the morning list


def test_a_card_whose_sending_raises_is_handled_the_same_way(journal):
    async def broken(text, buttons, approval_id=None):
        raise RuntimeError("telegram is on fire")

    out = asyncio.run(_broker(journal.conn, broken).propose(
        "update_policy", {"content": "new rules"}, "because"))
    assert out.startswith("NOT delivered")


def test_a_card_that_arrived_reads_as_before(journal):
    async def fine(text, buttons, approval_id=None):
        return True

    out = asyncio.run(_broker(journal.conn, fine).propose(
        "update_policy", {"content": "new rules"}, "because"))
    assert out.startswith("approval requested")


@pytest.mark.parametrize("payload", [[], "text", 7, None])
def test_a_payload_that_is_no_object_is_refused_before_anything_is_stored(journal, payload):
    async def fine(text, buttons, approval_id=None):
        return True

    out = asyncio.run(_broker(journal.conn, fine).propose("update_policy", payload, "because"))
    assert out.startswith("refused") and "JSON object" in out
    assert journal.conn.execute("SELECT COUNT(*) FROM approvals").fetchone()[0] == 0


# ------------------------------------------------------------ P-12: what a waking is told
def test_a_prompt_cannot_be_built_without_saying_which_journal():
    with pytest.raises(TypeError):
        context.build_system_prompt(CompanionConfig(), purpose="explore")


class Recorder:
    """A brain that keeps the keyword arguments of every waking it is asked for."""

    def __init__(self, result: WakingResult | None = None) -> None:
        self.calls: list[dict] = []
        self.result = result or WakingResult(ok=True, text="NOTHING_WORTH_SHARING")

    async def waking(self, prompt: str, **kw) -> WakingResult:
        self.calls.append({"prompt": prompt, **kw})
        return self.result


def _waiting_proposal(journal: Journal) -> None:
    with journal.conn:
        journal.conn.execute(
            "INSERT INTO approvals(id, ts, action_kind, spec, evidence, status, ttl_seconds, "
            "review) VALUES ('abc12345', ?, 'update_policy', '{}', 'why', 'pending', 600000, '')",
            (time.time(),))


def test_the_small_wakings_see_what_already_waits_for_owner(journal, monkeypatch):
    monkeypatch.setattr(research.capabilities, "route", lambda *a, **k: {})
    _waiting_proposal(journal)
    cfg = CompanionConfig()
    brain = Recorder()
    asyncio.run(research.research_cycle(brain, journal, cfg, None))
    asyncio.run(work_review.work_review(brain, journal, cfg, None))
    from agent.selfmod import reflection
    asyncio.run(reflection.weekly_reflection(brain, journal, cfg, None))
    asyncio.run(reflection.monthly_hindsight(brain, journal, cfg, None))
    assert len(brain.calls) == 4
    for call in brain.calls:
        assert "abc12345" in call["system_prompt"], call["purpose"]


# ------------------------------------------------- P-05: goals and wakings that read outside
def test_wakings_that_read_outside_text_cannot_rewrite_the_goals():
    for tools in (ideation.IDEATION_TOOLS, research.RESEARCH_TOOL_ALLOWLIST,
                  work_review.WORK_REVIEW_TOOLS):
        assert "mcp__companion__update_goals" not in tools
        assert "mcp__companion__remember" in tools
    assert "update_goals" not in ideation.IDEATION_PROMPT + research.RESEARCH_PROMPT \
        + work_review.WORK_REVIEW_PROMPT


def _feed(journal: Journal, n: int) -> None:
    with journal.conn:
        for i in range(n):
            journal.conn.execute(
                "INSERT INTO feed_items(ts, source, ext_id, title, score) VALUES (?,?,?,?,?)",
                (time.time(), "arxiv", f"id{i}", f"Paper {i}", 1.0))


def test_ideation_marks_its_prompt_as_outside_text_and_keeps_items_when_it_fails(journal):
    cfg = CompanionConfig(ideation_min_batch=2)
    _feed(journal, 4)
    failing = Recorder(WakingResult(ok=False, error="timeout"))
    assert asyncio.run(ideation.ideation_cycle(failing, journal, cfg, None)) is None
    assert failing.calls[0]["outside"] == ("feed items in my prompt",)
    new = journal.conn.execute("SELECT COUNT(*) FROM feed_items WHERE status='new'").fetchone()[0]
    assert new == 4                               # it read nothing: they stay new
    asyncio.run(ideation.ideation_cycle(Recorder(), journal, cfg, None))
    new = journal.conn.execute("SELECT COUNT(*) FROM feed_items WHERE status='new'").fetchone()[0]
    assert new == 0


# ------------------------------------------------------------ the start itself
def test_the_start_up_function_builds_every_part_and_hands_them_to_each_other(
        tmp_path, monkeypatch):
    """mount_components, RUN. It was the one function no test could call: a wrong
    argument name or a part built in the wrong order showed only when Fred was restarted.
    Telegram, the local port, the brain, the scheduler's loop and the attention loop are
    fakes; the database, the tool server, the gate, the executors, the jobs, the chat
    handler, the waiting wake-ups and the reading plan are the real ones."""
    from agent import runtime, scheduler as scheduler_mod
    from agent.common import paths
    from agent.core import health

    made: dict = {}

    class FakeTelegram:
        busy = False

        def __init__(self, cfg, stop_event, on_message, on_callback=None, pre_message=None):
            self.on_message, self.on_callback, self.pre_message = on_message, on_callback, pre_message
            self.sent: list[str] = []
            made["telegram"] = self

        async def send_to_owner(self, text, reply_markup=None, card_id=None) -> bool:
            self.sent.append(text)
            return True

        async def start(self) -> bool:
            return True

        async def stop(self) -> None:
            made["telegram_stopped"] = True

    class FakePort:
        def __init__(self, on_message) -> None:
            made["port"] = on_message

        async def start(self) -> None:
            return None

        async def stop(self) -> None:
            made["port_stopped"] = True

    class FakeBrain:
        busy = serving_owner = False
        on_auth_change = None

        def __init__(self, cfg) -> None:
            self.cfg = cfg

        def has_thread(self) -> bool:
            return False

    class FakeAttention:
        def __init__(self, brain, journal, cfg, companion_server, scheduler, send_to_owner,
                     capability_requests=None) -> None:
            made["attention"] = self
            self.brought: list = []

        def next_waking_hook(self, minutes, why, condition) -> None:
            self.brought.append((minutes, why))

        async def run(self, stop_event) -> None:
            return None

    async def no_loop(self, stop_event) -> None:
        return None

    for name in ("SKILLS_ACTIVE_DIR", "SKILL_DRAFTS_DIR"):
        folder = tmp_path / name.lower()
        folder.mkdir()
        monkeypatch.setattr(paths, name, folder)
    monkeypatch.setattr(paths, "DB_FILE", tmp_path / "start.sqlite")
    monkeypatch.setattr(scheduler_mod, "PROACTIVE_FILE", tmp_path / "proactive.json")
    monkeypatch.setattr(scheduler_mod.Scheduler, "run", no_loop)
    monkeypatch.setattr(runtime, "TelegramInterface", FakeTelegram)
    monkeypatch.setattr(runtime, "LocalServer", FakePort)
    monkeypatch.setattr(runtime, "Brain", FakeBrain)
    monkeypatch.setattr(runtime, "Attention", FakeAttention)
    monkeypatch.setattr(runtime.dev_score, "summary", lambda conn: "dev score: (not counted here)")
    monkeypatch.setattr(health, "boot_checks", lambda conn: ["the test's own finding"])
    cfg = CompanionConfig()
    cfg.autonomy_enabled, cfg.mail_enabled = True, False

    async def start() -> tuple[list, list]:
        stop_event, tasks, cleanup = asyncio.Event(), [], []
        stop_event.set()
        await runtime.mount_components(stop_event, tasks, cfg, cleanup)
        await asyncio.gather(*tasks)
        telegram = made["telegram"]
        # the parts reach each other: the chat handler, the gate's reply, the status text
        assert telegram.on_message.__self__.__class__.__name__ == "ChatHandler"
        assert telegram.pre_message.__self__ is telegram.on_message.__self__
        assert made["port"].__self__ is telegram.on_message.__self__
        status = telegram.status_extra()
        for part in ("tokens today", "proactive pings left", "pending approvals", "drives:",
                     "energy:", "mail: off"):
            assert part in status, part
        assert await telegram.on_callback("apr:nothing:y") is None
        assert "the test's own finding" in telegram.sent[0], "what the start checks is said"
        for step in cleanup:
            await step()
        return tasks, cleanup

    tasks, cleanup = asyncio.run(start())
    assert sorted(task.get_name() for task in tasks) == ["attention", "scheduler"]
    assert [step.__name__ for step in cleanup] == ["close_telegram", "close_local_port",
                                                  "stop_jobs", "close_database"], \
        "the database is closed last: every other step may still write"
    assert made.get("telegram_stopped") and made.get("port_stopped")
    assert isinstance(made["attention"], FakeAttention)
