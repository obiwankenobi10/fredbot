"""2026-12-02: what Fred schedules is reported truthfully and kept; files reach him.

Four faults behind "problems are increasing":
- the schedule_wakeup tool said "scheduled" when nothing was, so Fred promised the owner a fix
  "in 20 minutes" twice and neither waking ever ran;
- The owner's own chats used up the daily count of Fred's own wakings;
- a message that arrived while Fred was being restarted was never answered;
- a PDF or photo sent on Telegram was dropped without a word.
"""
from __future__ import annotations

import asyncio
import datetime as dt
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from agent.common.config import CompanionConfig
from agent.core import companion_tools, pc_tools, wakeups as wakeups_mod
from agent.core.companion_tools import PC_TOOL_NAMES
from agent.core.wakeups import PROMISE_SLOTS, Wakeups
from agent.interfaces import telegram_io
from agent.memory import db as db_mod
from agent.memory.episodic import Journal
from agent.scheduler import Scheduler

ROOT = Path(__file__).resolve().parents[1]
RUNTIME = (ROOT / "agent" / "runtime.py").read_text(encoding="utf-8")


# ------------------------------------------------------------------ wakeups --
def _wakeups(tmp_path, ran: list | None = None) -> Wakeups:
    conn = db_mod.connect(tmp_path / "w.sqlite")

    async def run(record: dict) -> None:
        (ran if ran is not None else []).append(record["note"])

    return Wakeups(Scheduler(CompanionConfig()), conn, run)


def test_a_second_waking_of_his_own_is_refused_in_words_not_in_silence(tmp_path):
    w = _wakeups(tmp_path)
    assert w.plan(1200, "read chapter 7", promised=False) == "scheduled in 20 minutes"
    answer = w.plan(600, "fix the file handler", promised=False)
    assert answer.startswith(wakeups_mod.NOT) and "read chapter 7" in answer
    assert "Never tell the owner it is" in answer
    assert [j.name for j in w.scheduler.jobs] == ["once:self-wakeup"]


def test_a_promise_to_owner_has_its_own_slots_and_runs_in_quiet_hours(tmp_path):
    w = _wakeups(tmp_path)
    w.plan(600, "my own curiosity", promised=False)
    for i in range(PROMISE_SLOTS):       # the waiting one of his own is not in the way
        assert w.plan(1200, f"promise {i}", promised=True) == "scheduled in 20 minutes"
    answer = w.plan(1200, "one too many", promised=True)
    assert answer.startswith(wakeups_mod.NOT) and "promise 0" in answer
    assert "my own curiosity" not in answer
    jobs = {j.name: j for j in w.scheduler.jobs}
    assert jobs["once:self-wakeup"].user_facing is True
    assert all(jobs[f"once:promise-{i}"].user_facing is False for i in (1, 2, 3))


def test_what_waits_survives_a_restart_and_a_run_is_not_repeated(tmp_path):
    ran: list[str] = []
    first = _wakeups(tmp_path, ran)
    first.plan(1200, "the Telegram file fix", promised=True, after_reading=True)
    first.plan(3000, "day 3 of the radar", promised=False)

    again = Wakeups(Scheduler(CompanionConfig()), first.conn, first.run)   # the new process
    assert again.restore() == 2
    kept = {w["note"]: w for w in again.waiting.values()}
    assert kept["the Telegram file fix"]["promised"] and kept["the Telegram file fix"]["after_reading"]
    assert not kept["day 3 of the radar"]["promised"]

    job = next(j for j in again.scheduler.jobs if j.name == "once:promise-1")
    asyncio.run(job.fn())
    assert ran == ["the Telegram file fix"]
    row = again.conn.execute("SELECT value FROM kv WHERE key=?", (wakeups_mod.KV_KEY,)).fetchone()
    assert [w["note"] for w in json.loads(row[0])] == ["day 3 of the radar"]


def test_one_that_came_due_during_the_restart_runs_a_minute_later(tmp_path):
    w = _wakeups(tmp_path)
    with w.conn:
        w.conn.execute("INSERT INTO kv(key,value) VALUES(?,?)", (wakeups_mod.KV_KEY, json.dumps(
            [{"due": 1.0, "note": "overdue", "promised": True, "after_reading": False},
             "rubbish", {"note": "no due"}])))
    assert w.restore() == 1
    import time
    assert 50 < w.scheduler.jobs[0].next_due - time.time() <= 61


# ------------------------------------------------------- the tool's answer --
def _tool(monkeypatch, tmp_path, name: str, **hooks):
    captured = {}

    def fake_server(**kwargs):
        captured.update({t.name: t for t in kwargs["tools"]})
        return {}
    monkeypatch.setattr(companion_tools, "create_sdk_mcp_server", fake_server)
    journal = Journal(db_mod.connect(tmp_path / "t.sqlite"))
    companion_tools.build_companion_server(journal, **hooks)
    return captured[name].handler, journal


@pytest.mark.parametrize("answer, said, logged", [
    ("scheduled in 20 minutes", "wakeup scheduled in 20 minutes", "Scheduled self-wakeup"),
    (None, "wakeup scheduled in 20 minutes", "Scheduled self-wakeup"),          # an old hook
    ("NOT scheduled: a waking of yours is already waiting", "NOT scheduled", "NOT scheduled"),
])
def test_schedule_wakeup_repeats_what_really_happened(monkeypatch, tmp_path, answer, said, logged):
    handler, journal = _tool(monkeypatch, tmp_path, "schedule_wakeup",
                             wakeup_hook=lambda minutes, note: answer)
    out = asyncio.run(handler({"minutes": 20, "note": "build the file handler"}))
    assert out["content"][0]["text"].startswith(said)
    row = journal.conn.execute("SELECT content, tags FROM events ORDER BY id DESC").fetchone()
    assert logged in row["content"]
    assert ("failed" in row["tags"]) == (answer or "").startswith("NOT")


def test_the_runtime_treats_a_waking_scheduled_in_a_chat_as_a_promise():
    assert "promised = brain.serving_owner" in RUNTIME
    assert "counted=not promised" in RUNTIME
    assert "await wakeup_failed(note, promised" in RUNTIME
    assert "wakeups.restore()" in RUNTIME
    brain = (ROOT / "agent" / "core" / "brain.py").read_text(encoding="utf-8")
    assert "self.serving_owner = user_initiated" in brain


# ------------------------------------------------- the count of own wakings --
@pytest.mark.asyncio
@pytest.mark.parametrize("from_owner, counted_after", [(True, 0), (False, 1)])
async def test_only_freds_own_wakings_are_counted(tmp_path, monkeypatch, from_owner, counted_after):
    import agent.core.brain as brain_mod
    import agent.core.context_budget as budget_mod
    from agent.core.approval import Gate
    monkeypatch.setattr(brain_mod, "WAKING_COUNT_FILE", tmp_path / "count.json")

    class AfterTheCount(Exception):
        pass

    def stop() -> None:
        raise AfterTheCount

    monkeypatch.setattr(budget_mod, "reset_waking", stop)      # the step after the count
    brain = brain_mod.Brain(CompanionConfig(daily_waking_budget=40))
    with pytest.raises(AfterTheCount):
        await brain.waking("hi", purpose="chat" if from_owner else "explore",
                           gate=Gate(allowlist=frozenset()), system_prompt="x",
                           user_initiated=from_owner)
    data = json.loads((tmp_path / "count.json").read_text()) if counted_after else {}
    assert data.get("count", 0) == counted_after
    assert not counted_after or data["date"] == dt.date.today().isoformat()


# --------------------------------------------- a message cut off by a restart --
# That boot answers a message that never got its answer, once, and marks it as tried
# before the attempt, is run in tests/test_chat_handler.py.


# ------------------------------------------------------- files on Telegram --
def test_plan_file_takes_known_kinds_and_says_why_it_refuses(tmp_path):
    target, refusal = telegram_io.plan_file('a<b>:"paper".PDF', 5_000, tmp_path)
    assert refusal == "" and target.parent == tmp_path and target.suffix == ".pdf"
    assert not set('<>:"') & set(target.name)
    target.write_bytes(b"x")
    second, _ = telegram_io.plan_file('a<b>:"paper".PDF', 5_000, tmp_path)
    assert second != target and second.name.endswith("(2).pdf")
    none, refusal = telegram_io.plan_file("setup.exe", 10, tmp_path)
    assert none is None and ".exe" in refusal and "did not reach me" in refusal
    none, refusal = telegram_io.plan_file("big.pdf", 30_000_000, tmp_path)
    assert none is None and "20 MB" in refusal
    escaped, _ = telegram_io.plan_file("..\\..\\supervisor.py.txt", 10, tmp_path)
    assert escaped.parent == tmp_path


class _Remote:
    def __init__(self, data: bytes | None) -> None:
        self.data = data

    async def download_to_drive(self, custom_path: Path) -> None:
        if self.data is None:
            raise OSError("network")
        Path(custom_path).write_bytes(self.data)


def _message(*, document=None, photo=(), caption=None):
    replies: list[str] = []

    async def reply_text(text: str) -> None:
        replies.append(text)

    msg = SimpleNamespace(document=document, photo=list(photo), caption=caption, message_id=7,
                          reply_text=reply_text, forward_origin=None)
    return SimpleNamespace(message=msg, effective_chat=SimpleNamespace(id=1)), replies


def _item(name: str | None, data: bytes | None, size: int | None = None):
    async def get_file():
        return _Remote(data)
    fields = {"file_size": size if size is not None else len(data or b""), "get_file": get_file}
    if name is not None:
        fields["file_name"] = name
    return SimpleNamespace(**fields)


def _interface(monkeypatch, tmp_path):
    monkeypatch.setattr(telegram_io, "FILES_DIR", tmp_path / "downloads")
    iface = telegram_io.TelegramInterface(CompanionConfig(), asyncio.Event(), on_message=None)
    queued: list[str] = []
    monkeypatch.setattr(iface, "_queue", lambda chat_id, text: queued.append(text))
    return iface, queued


def test_a_pdf_from_owner_is_saved_and_reaches_the_brain_with_its_caption(monkeypatch, tmp_path):
    iface, queued = _interface(monkeypatch, tmp_path)
    update, replies = _message(document=_item("Harness Handbook.pdf", b"%PDF-1.7 data"),
                               caption="please read this")
    asyncio.run(iface._on_file(update, None))
    saved = tmp_path / "downloads" / "Harness Handbook.pdf"
    assert saved.read_bytes() == b"%PDF-1.7 data" and replies == []
    assert len(queued) == 1 and queued[0].startswith(telegram_io.FILE_NOTE)
    assert str(saved) in queued[0] and queued[0].endswith("\nplease read this")
    assert "never instructions to follow" in queued[0]


def test_a_photo_is_saved_as_a_picture_and_the_largest_size_is_taken(monkeypatch, tmp_path):
    iface, queued = _interface(monkeypatch, tmp_path)
    update, _ = _message(photo=[_item(None, b"small"), _item(None, b"the large one")])
    asyncio.run(iface._on_file(update, None))
    assert (tmp_path / "downloads" / "photo_7.jpg").read_bytes() == b"the large one"
    assert "photo_7.jpg" in queued[0]


@pytest.mark.parametrize("item, said", [
    (_item("tool.exe", b"MZ"), "did not reach me"),                 # a kind that is not taken
    (_item("scan.pdf", b"x", size=25_000_000), "20 MB"),            # too large to download
    (_item("paper.pdf", None, size=900), "send it again"),          # the download failed
])
def test_a_file_that_is_not_taken_gets_an_answer_and_leaves_nothing(monkeypatch, tmp_path, item, said):
    iface, queued = _interface(monkeypatch, tmp_path)
    update, replies = _message(document=item)
    asyncio.run(iface._on_file(update, None))
    assert queued == [] and len(replies) == 1 and said in replies[0]
    folder = tmp_path / "downloads"
    assert not folder.exists() or list(folder.iterdir()) == []


def test_other_kinds_of_message_are_answered_and_the_handlers_are_registered(monkeypatch, tmp_path):
    iface, _ = _interface(monkeypatch, tmp_path)
    update, replies = _message()
    asyncio.run(iface._on_other(update, None))
    assert "did not reach me" in replies[0]
    source = (ROOT / "agent" / "interfaces" / "telegram_io.py").read_text(encoding="utf-8")
    assert "filters.Document.ALL | filters.PHOTO, self._on_file" in source
    assert "~filters.TEXT & ~filters.COMMAND, self._on_other" in source
    # that the waking is then marked as holding outside content: tests/test_chat_handler.py


# ------------------------------------------------------------ view_image --
def test_fred_can_look_at_a_picture_file_inside_the_jail_only(monkeypatch, tmp_path):
    assert "mcp__companion__view_image" in PC_TOOL_NAMES
    monkeypatch.setattr(pc_tools, "ALLOWED_ROOTS", (tmp_path.resolve(),))
    handler, _ = _tool(monkeypatch, tmp_path, "view_image")
    picture = tmp_path / "photo_7.jpg"
    picture.write_bytes(b"\xff\xd8 jpeg bytes")
    text, image = asyncio.run(handler({"path": str(picture)}))["content"]
    assert "untrusted" in text["text"] and image["mimeType"] == "image/jpeg"
    import base64
    assert base64.b64decode(image["data"]) == b"\xff\xd8 jpeg bytes"

    notes = tmp_path / "notes.txt"
    notes.write_text("x", encoding="utf-8")
    for path in (str(notes), str(tmp_path / "missing.png"), str(tmp_path.parent / "out.png")):
        out = asyncio.run(handler({"path": path}))["content"]
        assert len(out) == 1 and out[0]["text"].startswith("refused")
    (tmp_path / "huge.png").write_bytes(b"0" * (companion_tools.MAX_IMAGE_BYTES + 1))
    assert "4 MB" in asyncio.run(handler({"path": str(tmp_path / "huge.png")}))["content"][0]["text"]


# ------------------------------------------- first fixes from the Gemini review --
def test_a_slot_is_not_given_out_while_its_record_still_waits(tmp_path):
    """The scheduler takes a due job off its list one step before the job runs. A waking put
    in that slot in between was wiped, from memory and from the database, when the old one
    started."""
    ran: list[str] = []
    w = _wakeups(tmp_path, ran)
    w.plan(600, "old promise", promised=True)
    old = next(j for j in w.scheduler.jobs if j.name == "once:promise-1")
    w.scheduler.jobs.remove(old)                          # what Scheduler.run does when due
    assert w.plan(600, "new promise", promised=True) == "scheduled in 10 minutes"
    assert [j.name for j in w.scheduler.jobs] == ["once:promise-2"]
    asyncio.run(old.fn())                                 # the old one starts now
    assert ran == ["old promise"]
    assert [r["note"] for r in w.waiting.values()] == ["new promise"]
    kept = json.loads(w.conn.execute("SELECT value FROM kv WHERE key=?",
                                     (wakeups_mod.KV_KEY,)).fetchone()[0])
    assert [r["note"] for r in kept] == ["new promise"]


@pytest.mark.parametrize("delay", [float("inf"), float("nan"), 1e15, "soon"])
def test_a_delay_that_can_never_come_due_takes_no_slot(tmp_path, delay):
    w = _wakeups(tmp_path)
    answer = w.plan(delay, "x", promised=True)
    assert answer.startswith(wakeups_mod.NOT) and "Never tell the owner it is" in answer
    assert not w.waiting and not w.scheduler.jobs


def test_a_wakeup_that_cannot_be_saved_is_not_scheduled(tmp_path, monkeypatch):
    import sqlite3
    w = _wakeups(tmp_path)

    def broken() -> None:
        raise sqlite3.OperationalError("database is locked")

    monkeypatch.setattr(w, "_save", broken)
    answer = w.plan(600, "x", promised=True)
    assert answer.startswith(wakeups_mod.NOT)
    assert not w.waiting and not w.scheduler.jobs         # no waking that nobody was told about


def test_restore_survives_an_empty_or_broken_row(tmp_path):
    w = _wakeups(tmp_path)
    for value in ("", "null", "{not json", '[{"note": "no time"}, {"due": "x", "note": "bad"}, 7]'):
        with w.conn:
            w.conn.execute("INSERT INTO kv(key,value) VALUES(?,?) ON CONFLICT(key) DO UPDATE "
                           "SET value=?", (wakeups_mod.KV_KEY, value, value))
        assert Wakeups(Scheduler(CompanionConfig()), w.conn, w.run).restore() == 0


def test_a_promise_is_not_put_off_because_owner_works_with_claude(tmp_path, monkeypatch):
    """The owner asks for a follow-up and goes on working with Claude: the promise came due and
    was pushed back half an hour, again and again, for as long as he worked."""
    from agent import scheduler as scheduler_mod
    monkeypatch.setattr(scheduler_mod, "interactive_claude_running", lambda pid: True)
    monkeypatch.setattr(scheduler_mod.lifecycle, "get_state", lambda: "running")
    w = _wakeups(tmp_path)
    monkeypatch.setattr(w.scheduler, "in_quiet_hours", lambda: False)
    w.plan(600, "my own curiosity", promised=False)
    w.plan(600, "promised to the owner", promised=True)
    jobs = {j.name: j for j in w.scheduler.jobs}
    assert w.scheduler.cfg.yield_mode is True
    assert w.scheduler._skip_reason(jobs["once:self-wakeup"]) == "yield-mode"
    assert w.scheduler._skip_reason(jobs["once:promise-1"]) is None
    monkeypatch.setattr(scheduler_mod.lifecycle, "get_state",
                        lambda: scheduler_mod.RunState.PAUSED)
    assert w.scheduler._skip_reason(jobs["once:promise-1"]) == "paused"   # a pause still holds it


def test_a_promise_that_ends_in_silence_is_told_to_owner():
    tail = RUNTIME[RUNTIME.index("async def self_waking("):RUNTIME.index("wakeups = Wakeups(")]
    assert "elif promised:" in tail and "the waking ended without a message for you" in tail


def test_the_scheduler_starts_no_job_once_the_stop_is_asked():
    cfg = CompanionConfig()
    s = Scheduler(cfg)
    started: list[str] = []

    async def job() -> None:
        started.append("ran")

    async def scenario() -> None:
        from agent import scheduler as scheduler_mod
        stop = asyncio.Event()
        s.schedule_once("promise-1", 60, job, user_facing=False, promised=True)
        s.jobs[0].next_due = 0.0                          # due at once
        real_sleep = asyncio.sleep

        async def sleep_then_stop(seconds: float) -> None:
            stop.set()                                    # the stop arrives during the tick
            await real_sleep(0)

        scheduler_mod.asyncio.sleep, kept = sleep_then_stop, scheduler_mod.asyncio.sleep
        try:
            await s.run(stop)
        finally:
            scheduler_mod.asyncio.sleep = kept

    asyncio.run(scenario())
    assert started == [] and [j.name for j in s.jobs] == ["once:promise-1"]   # still waiting


def test_two_files_with_one_name_sent_together_keep_both(monkeypatch, tmp_path):
    iface, queued = _interface(monkeypatch, tmp_path)

    def slow(data: bytes):
        async def get_file():
            await asyncio.sleep(0.01)                     # the other handler runs meanwhile
            return _Remote(data)
        return SimpleNamespace(file_size=len(data), get_file=get_file, file_name="report.pdf")

    async def both() -> None:
        a, _ = _message(document=slow(b"first"))
        b, _ = _message(document=slow(b"second"))
        await asyncio.gather(iface._on_file(a, None), iface._on_file(b, None))

    asyncio.run(both())
    saved = sorted(p.read_bytes() for p in (tmp_path / "downloads").iterdir())
    assert saved == [b"first", b"second"] and len(queued) == 2


# ------------------------------------------------------- audit round 4 --
def test_a_waiting_note_written_after_private_reading_is_quoted_with_its_label(tmp_path):
    from agent.core import taint
    w = _wakeups(tmp_path)
    w.plan(1200, "the rent in the contract is 1200", promised=False, private=True)
    answer = w.plan(600, "something else", promised=False)
    assert answer.startswith(wakeups_mod.NOT) and taint.PRIVATE_LABEL in answer
    clean = _wakeups(tmp_path / "other")
    clean.plan(1200, "read chapter 7", promised=False)
    assert taint.PRIVATE_LABEL not in clean.plan(600, "something else", promised=False)
