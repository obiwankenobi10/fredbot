"""Work that was lost without a word (Gemini review 2026-12-02, roadmap step 4).

C-05 feed items consumed by a waking that never ran; C-11 the answer format that was never
capped; C-15 a message dropped for starting with "Nothing"; P-10 held thoughts marked as
delivered before the brief existed; P-11 "yesterday's" spend that was this morning's.
Behaviour only: a fake brain, a scratch database, no source text.
"""
from __future__ import annotations

import asyncio
import datetime as dt
import sys
import time
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pytest

from agent.common.config import CompanionConfig
from agent.core import attention as attention_mod
from agent.core import context_budget, replies, wake_gate
from agent.core.attention import Attention
from agent.core.brain import WakingResult
from agent.memory import db as db_mod
from agent.memory.episodic import Journal
from agent.senses import brief as brief_mod


@pytest.fixture()
def journal(tmp_path):
    conn = db_mod.connect(tmp_path / "s.sqlite")
    yield Journal(conn)
    conn.close()


class Brain:
    """Answers every waking with the result it was given, and remembers the prompt."""

    def __init__(self, result: WakingResult) -> None:
        self.result = result
        self.prompts: list[str] = []

    async def waking(self, prompt: str, **kw) -> WakingResult:
        self.prompts.append(prompt)
        return self.result


class Scheduler:
    def __init__(self, budget: int = 3, quiet: bool = False) -> None:
        self.budget, self.quiet, self.spent = budget, quiet, 0

    def in_quiet_hours(self) -> bool:
        return self.quiet

    def proactive_budget_left(self) -> int:
        return self.budget - self.spent

    def spend_proactive(self) -> None:
        self.spent += 1

    def try_spend_proactive(self) -> bool:
        if self.proactive_budget_left() <= 0:
            return False
        self.spent += 1
        return True


def _feed(journal: Journal, n: int = 4) -> None:
    with journal.conn:
        for i in range(n):
            journal.conn.execute(
                "INSERT INTO feed_items(ts, source, ext_id, title, summary, url, score) "
                "VALUES (?,?,?,?,?,?,?)",
                (time.time(), "arxiv", f"id{i}", f"Paper {i}", "abstract", f"https://x/{i}", 1.0))


def _new_items(journal: Journal) -> int:
    return journal.conn.execute(
        "SELECT COUNT(*) FROM feed_items WHERE status='new'").fetchone()[0]


def _attention(journal: Journal, result: WakingResult, scheduler: Scheduler | None = None):
    sent: list[str] = []

    async def send(text: str) -> bool:
        sent.append(text)
        return True

    brain = Brain(result)
    att = Attention(brain, journal, CompanionConfig(), None, scheduler or Scheduler(), send)
    return att, brain, sent


def _state():
    drives = SimpleNamespace(dominant=lambda: ("curiosity", 0.9), as_text=lambda: "curiosity 0.9")
    energy = SimpleNamespace(as_text=lambda: "energy fine", can_act=lambda: True)
    return drives, energy


# ------------------------------------------------- C-05: a waking that never ran
def test_a_failed_waking_leaves_its_feed_items_unread_and_says_so(journal, monkeypatch):
    monkeypatch.setattr(attention_mod.capabilities, "route", lambda *a, **k: {})
    _feed(journal)
    att, brain, sent = _attention(journal, WakingResult(ok=False, error="auth expired"))
    ran = asyncio.run(att._free_waking(*_state()))
    assert ran is False
    assert "Paper 0" in brain.prompts[0]                 # it was shown them
    assert _new_items(journal) == 4                      # and they are still new
    failure = journal.conn.execute(
        "SELECT content FROM events WHERE tags='failure'").fetchone()
    assert failure and "auth expired" in failure["content"]
    assert sent == []


def test_a_waking_that_ran_consumes_what_it_was_shown(journal, monkeypatch):
    monkeypatch.setattr(attention_mod.capabilities, "route", lambda *a, **k: {})
    _feed(journal)
    att, _brain, sent = _attention(journal, WakingResult(ok=True, text="A find worth your time."))
    assert asyncio.run(att._free_waking(*_state())) is True
    assert _new_items(journal) == 0
    assert sent == ["A find worth your time."]


def test_no_baseline_is_recorded_after_a_failed_waking(journal, monkeypatch):
    recorded: list[int] = []
    monkeypatch.setattr(wake_gate, "record_baseline", lambda conn, queue_sig=None: recorded.append(1))
    monkeypatch.setattr(wake_gate, "check", lambda conn, queue_sig=None: SimpleNamespace(
        wake=True, reasons=["new material"]))
    monkeypatch.setattr(wake_gate, "queue_signature", lambda: "sig")
    monkeypatch.setattr(attention_mod.lifecycle, "get_state",
                        lambda: attention_mod.RunState.RUNNING)
    monkeypatch.setattr(attention_mod, "compute_energy", lambda j, c: _state()[1])
    monkeypatch.setattr(attention_mod, "compute_drives", lambda j, c: _state()[0])
    cfg = CompanionConfig()
    cfg.yield_mode = False
    outcomes = iter([False, True])
    att, _brain, _sent = _attention(journal, WakingResult(ok=True))
    att.cfg = cfg

    async def fake_waking(drives, energy):
        return next(outcomes)

    att._free_waking = fake_waking
    asyncio.run(att._tick())
    assert recorded == []                                # the failed one: no baseline
    att.last_waking = 0.0
    asyncio.run(att._tick())
    assert recorded == [1]                               # the one that ran: baseline


# ------------------------------------------------- C-15: the word that means nothing
@pytest.mark.parametrize("text, silent", [
    ("NOTHING", True), ("nothing.", True), ("", True), ("  \n ", True),
    ("Notes saved to my workspace.\n\nNOTHING", True),
    ("NOTHING\n\n(I read two papers and kept neither.)", True),
    ("Nothing urgent, but the Aldridge paper deserves ten minutes of yours.", False),
    ("There is nothing new on the feeds; one repository is worth a look: X.", False),
    ("Nothing\nurgent", True),                            # the word alone on the first line
])
def test_nothing_counts_as_a_line_not_as_the_first_word(text, silent):
    assert replies.is_silent(text, "NOTHING") is silent


def test_quiet_is_read_the_same_way():
    assert replies.is_silent("I am saving my notes.\nQUIET", "QUIET")
    assert replies.is_silent("**QUIET**", "QUIET")
    assert not replies.is_silent("Quiet day on the feeds, one thing though: X.", "QUIET")


def test_a_message_that_begins_with_nothing_reaches_owner(journal, monkeypatch):
    monkeypatch.setattr(attention_mod.capabilities, "route", lambda *a, **k: {})
    text = "Nothing urgent, but the Aldridge paper deserves ten minutes of yours."
    att, _brain, sent = _attention(journal, WakingResult(ok=True, text=text))
    asyncio.run(att._free_waking(*_state()))
    assert sent == [text]


def test_a_reply_that_ends_in_nothing_is_not_sent(journal, monkeypatch):
    monkeypatch.setattr(attention_mod.capabilities, "route", lambda *a, **k: {})
    att, _brain, sent = _attention(
        journal, WakingResult(ok=True, text="Notes saved to my workspace.\n\nNOTHING"))
    asyncio.run(att._free_waking(*_state()))
    assert sent == []


# ------------------------------------------------- C-11: the answer format never capped
def _capper(payload, tool: str = "mcp__searxng__web_url_read", limit: int = 1000):
    context_budget.reset_waking()
    hook = context_budget.make_result_capper(limit)
    return asyncio.run(hook({"tool_name": tool, "tool_response": payload}, None, None))


def test_a_bare_list_of_text_blocks_is_capped_and_counted():
    before = dict(context_budget.STATS)
    payload = [{"type": "text", "text": "q" * 40_000}]
    out = _capper(payload)
    new = out["hookSpecificOutput"]["updatedMCPToolOutput"]
    assert isinstance(new, list) and new[0]["type"] == "text"
    assert new[0]["text"].startswith("q" * 1000) and "truncated by the context budget" in new[0]["text"]
    assert len(new[0]["text"]) < 2000
    assert context_budget.STATS["capped"] == before["capped"] + 1
    assert context_budget.STATS["chars_in"] == before["chars_in"] + 40_000
    assert context_budget.WAKING["mcp__searxng__web_url_read"] == 40_000


def test_pictures_pass_and_one_budget_covers_the_whole_list():
    image = {"type": "image", "data": "aGVsbG8=", "mimeType": "image/png"}
    payload = [{"type": "text", "text": "a" * 600}, image, {"type": "text", "text": "b" * 600},
               {"type": "text", "text": "c" * 600}]
    new, orig, saved = context_budget._cap_payload(payload, 1000)
    assert orig == 1800 and saved == 800
    assert new[0]["text"] == "a" * 600 and new[1] is image
    assert new[2]["text"].startswith("b" * 400) and "truncated" in new[2]["text"]
    assert len(new) == 3                                  # the third text is dropped


def test_text_dropped_at_an_exact_boundary_is_still_announced():
    payload = {"content": [{"type": "text", "text": "a" * 1000}, {"type": "text", "text": "b" * 50}]}
    new, orig, saved = context_budget._cap_payload(payload, 1000)
    assert saved == 50 and orig == 1050
    assert len(new["content"]) == 1 and "truncated by the context budget" in new["content"][0]["text"]


def test_small_answers_of_every_shape_are_left_alone():
    for payload in ("short", [{"type": "text", "text": "short"}], ["a", "b"],
                    {"content": [{"type": "text", "text": "short"}]}, {"other": 1}, None, 7):
        assert _capper(payload) == {}


# ------------------------------------------------- P-10, P-11: the morning brief
def _hold(journal: Journal, text: str, tags: str = "held,idea", hours_ago: float = 5) -> int:
    event = journal.record("fact", f"HELD_FOR_MORNING: {text}", provenance="self-inferred",
                           tags=tags)
    with journal.conn:
        journal.conn.execute("UPDATE events SET ts=? WHERE id=?",
                             (time.time() - hours_ago * 3600, event))
    return event


def _tags(journal: Journal, event: int) -> str:
    return journal.conn.execute("SELECT tags FROM events WHERE id=?", (event,)).fetchone()["tags"]


def _brief(journal: Journal, brain: Brain, monkeypatch) -> str | None:
    monkeypatch.setattr(brief_mod.context, "build_system_prompt", lambda *a, **k: "system")
    return asyncio.run(brief_mod.morning_brief(brain, journal, CompanionConfig(), None, None))


def test_a_failed_brief_keeps_what_was_held_and_the_next_one_delivers_it(journal, monkeypatch):
    held = _hold(journal, "the Aldridge paper matters for the price screener")
    assert _brief(journal, Brain(WakingResult(ok=False, error="timeout")), monkeypatch) is None
    assert _tags(journal, held) == "held,idea"
    brain = Brain(WakingResult(ok=True, text="Morning. One thing I held: the Aldridge paper."))
    assert _brief(journal, brain, monkeypatch)
    assert "Aldridge paper matters" in brain.prompts[0]
    assert _tags(journal, held) == "delivered,idea"
    again = Brain(WakingResult(ok=True, text="Morning."))
    _brief(journal, again, monkeypatch)
    assert "Aldridge" not in again.prompts[0]             # delivered once


def test_thoughts_marked_the_old_way_are_not_offered_again(journal, monkeypatch):
    old = _hold(journal, "an old thought", tags="held_done,idea")
    brain = Brain(WakingResult(ok=True, text="Morning."))
    _brief(journal, brain, monkeypatch)
    assert "an old thought" not in brain.prompts[0]
    assert _tags(journal, old) == "held_done,idea"


def test_an_empty_brief_does_not_swallow_what_was_held(journal, monkeypatch):
    held = _hold(journal, "still worth saying")
    assert _brief(journal, Brain(WakingResult(ok=True, text="  ")), monkeypatch) is None
    assert _tags(journal, held) == "held,idea"


def _waking_at(journal: Journal, when: dt.datetime, tokens: int, cost: float) -> None:
    with journal.conn:
        journal.conn.execute(
            "INSERT INTO wakings(ts, purpose, ok, cost_usd, input_tokens, output_tokens) "
            "VALUES (?,?,1,?,?,0)", (when.timestamp(), "explore", cost, tokens))


def test_yesterday_means_the_whole_previous_day_on_this_pcs_clock(journal, monkeypatch):
    today = dt.datetime.combine(dt.date.today(), dt.time.min)
    _waking_at(journal, today - dt.timedelta(hours=30), 9_000, 0.9)      # the day before
    _waking_at(journal, today - dt.timedelta(hours=14), 100_000, 1.0)    # yesterday 10:00
    _waking_at(journal, today - dt.timedelta(minutes=30), 50_000, 0.5)   # yesterday 23:30
    if dt.datetime.now() - today > dt.timedelta(seconds=30):
        _waking_at(journal, today + dt.timedelta(seconds=10), 7_000, 0.07)   # today 00:00:10
        assert journal.tokens_today() == (7_000, pytest.approx(0.07))
    assert journal.tokens_yesterday() == (150_000, pytest.approx(1.5))
    brain = Brain(WakingResult(ok=True, text="Morning."))
    _brief(journal, brain, monkeypatch)
    assert "yesterday ~150000 tokens ($1.50)" in brain.prompts[0]


# ------------------------------------------------- audit round 4: a held message keeps its label
def test_a_message_held_for_the_morning_keeps_the_label_of_the_waking_that_wrote_it(
        journal, monkeypatch):
    from agent.core import taint
    monkeypatch.setattr(attention_mod.capabilities, "route", lambda *a, **k: {})
    quiet = Scheduler(quiet=True)
    att, _brain, sent = _attention(
        journal, WakingResult(ok=True, text="The contract says the rent is 1200.",
                              outside=[taint.PRIVATE]), quiet)
    asyncio.run(att._free_waking(*_state()))
    held = journal.conn.execute("SELECT content FROM events WHERE tags='held,idea'").fetchone()
    assert sent == [] and held["content"].startswith(taint.PRIVATE_PREFIX)
    att, _brain, _sent = _attention(journal, WakingResult(ok=True, text="A public find."), quiet)
    asyncio.run(att._free_waking(*_state()))
    clean = journal.conn.execute("SELECT content FROM events WHERE tags='held,idea' "
                                 "ORDER BY id DESC").fetchone()
    assert clean["content"].startswith("HELD_FOR_MORNING: A public find.")
