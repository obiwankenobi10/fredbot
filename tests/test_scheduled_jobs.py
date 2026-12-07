"""The jobs Fred runs by the clock, run here with a fake brain (review finding T-06).

Until 2026-12-02 the night consolidation and the work review were only imported by the
tests, the research cycle was only searched as text, FeedGatherer.gather() was never
called, and the mail poll was tested with its fetch replaced. Faults in all of them
shipped unseen (a waking without the journal, update_goals during web reading, an X
counter that did not count, a mail connection with no time limit). The morning brief has
its tests in tests/test_silent_loss.py.

No CLI, no network, no real state: a scratch database, a brain that records what it is
asked for, fetchers replaced by lists.
"""
from __future__ import annotations

import asyncio
import sys
import time
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import pytest

from agent.common.config import CompanionConfig
from agent.core import capabilities, taint
from agent.core.brain import WakingResult
from agent.memory import consolidation, context
from agent.memory import db as db_mod
from agent.memory.episodic import Journal
from agent.senses import feeds, mail, research, work_review
from agent.senses.feeds import FeedGatherer, FeedItem
from agent.senses.mail import MailItem, MailSense

IDENTITY_TOOLS = {"mcp__companion__update_goals", "mcp__companion__update_user_model",
                  "mcp__companion__update_persona"}


class FakeBrain:
    def __init__(self, *replies: WakingResult) -> None:
        self.replies, self.calls = list(replies), []

    async def waking(self, prompt: str, **kw) -> WakingResult:
        self.calls.append(SimpleNamespace(prompt=prompt, **kw))
        return self.replies.pop(0) if self.replies else WakingResult(ok=True, text="ok")


@pytest.fixture()
def journal(tmp_path):
    taint.reset()
    conn = db_mod.connect(tmp_path / "t.sqlite")
    yield Journal(conn)
    conn.close()


@pytest.fixture(autouse=True)
def hermetic(monkeypatch, tmp_path):
    seen: list[dict] = []

    def system_prompt(cfg, *, purpose, journal, **kw):
        seen.append({"purpose": purpose, "journal": journal, **kw})
        return f"WORK for {purpose}"
    monkeypatch.setattr(context, "build_system_prompt", system_prompt)
    monkeypatch.setattr(capabilities, "load_server_specs", lambda: {
        name: {"command": "x"} for name in (*capabilities.CORE_SERVERS, "paper-search-mcp",
                                            "github")})
    monkeypatch.setattr(db_mod, "backup", lambda conn=None: tmp_path / "backup.sqlite")
    return seen


def run(coro):
    return asyncio.run(coro)


def wakings(journal: Journal) -> list[tuple[str, int]]:
    return [(r["purpose"], r["ok"]) for r in
            journal.conn.execute("SELECT purpose, ok FROM wakings ORDER BY id")]


def events(journal: Journal, kind: str) -> list:
    return journal.conn.execute("SELECT content, provenance, tags FROM events WHERE kind=? "
                                "ORDER BY id", (kind,)).fetchall()


# ------------------------------------------------------------------ night consolidation
def test_consolidation_shows_the_day_and_may_only_remember(journal, hermetic):
    journal.record("exchange", "the owner: hello | Me: hi", provenance="user-said", tags="chat")
    journal.record("mail", "From bank: your statement", provenance="mail-observed")
    brain = FakeBrain(WakingResult(ok=True, text="Promoted one episode.", cost_usd=0.02,
                                   usage={"input_tokens": 900, "output_tokens": 40}))
    report = run(consolidation.consolidate(brain, journal, CompanionConfig(), "server"))
    assert report == "Promoted one episode."
    call = brain.calls[0]
    assert call.purpose == "consolidation"
    assert call.gate.allowlist == frozenset({"mcp__companion__remember"}), \
        "it reads mail and web lines: it may add to memory, never rewrite who Fred is"
    assert "[exchange|user-said] the owner: hello" in call.prompt
    assert "[mail|mail-observed] From bank" in call.prompt
    assert hermetic[0]["journal"] is journal and hermetic[0]["with_skills"] is False
    assert wakings(journal) == [("consolidation", 1)]


def test_consolidation_of_a_quiet_or_failed_night_reports_nothing(journal):
    assert run(consolidation.consolidate(FakeBrain(), journal, CompanionConfig(), None)) is None
    assert wakings(journal) == [], "no events, no waking"
    journal.record("fact", "one line")
    quiet = FakeBrain(WakingResult(ok=True, text="QUIET_DAY"))
    assert run(consolidation.consolidate(quiet, journal, CompanionConfig(), None)) is None
    failed = FakeBrain(WakingResult(ok=False, error="timeout"))
    assert run(consolidation.consolidate(failed, journal, CompanionConfig(), None)) is None
    assert wakings(journal) == [("consolidation", 1), ("consolidation", 0)]


def test_consolidation_drops_old_raw_lines_and_keeps_what_was_distilled(journal):
    old = time.time() - (consolidation.RAW_EXCHANGE_RETENTION_DAYS + 2) * 86400
    for kind in ("exchange", "mail", "fact", "reflection"):
        journal.record(kind, f"an old {kind}")
    with journal.conn:
        journal.conn.execute("UPDATE events SET ts=?", (old,))
    journal.record("exchange", "a new exchange")
    run(consolidation.consolidate(FakeBrain(), journal, CompanionConfig(), None))
    kept = [r["content"] for r in journal.conn.execute("SELECT content FROM events ORDER BY id")]
    assert kept == ["an old fact", "an old reflection", "a new exchange"]


# ------------------------------------------------------------------ research cycle
def test_research_reads_the_web_without_the_tools_that_rewrite_fred(journal, hermetic):
    brain = FakeBrain(WakingResult(ok=True, text="A paper on agents: https://example.org/p",
                                   outside=["web_url_read"]))
    digest = run(research.research_cycle(brain, journal, CompanionConfig(), "server"))
    assert digest.startswith("A paper on agents")
    call = brain.calls[0]
    assert call.purpose == "research" and not IDENTITY_TOOLS & call.gate.allowlist
    assert "mcp__companion__remember" in call.gate.allowlist
    attached = set(call.mcp_servers) - {"companion"}
    assert attached and attached == set(call.gate.read_only_servers), \
        "what is attached is what the gate knows"
    assert hermetic[0]["journal"] is journal, "it sees Fred's commitments and what waits"
    shared = events(journal, "action")[-1]
    assert shared["content"].startswith("Research digest shared:")
    assert shared["provenance"] == "web-observed" and wakings(journal) == [("research", 1)]


def test_research_that_finds_nothing_or_fails_shares_nothing(journal):
    quiet = FakeBrain(WakingResult(ok=True, text="NOTHING_WORTH_SHARING"))
    assert run(research.research_cycle(quiet, journal, CompanionConfig(), None)) is None
    assert "nothing cleared the share bar" in events(journal, "action")[-1]["content"]
    failed = FakeBrain(WakingResult(ok=False, error="timeout"))
    assert run(research.research_cycle(failed, journal, CompanionConfig(), None)) is None
    assert len(events(journal, "action")) == 1 and wakings(journal)[-1] == ("research", 0)


def test_a_digest_written_while_a_private_file_was_held_keeps_the_label(journal):
    brain = FakeBrain(WakingResult(ok=True, text="What the file said.", outside=[taint.PRIVATE]))
    run(research.research_cycle(brain, journal, CompanionConfig(), None))
    assert events(journal, "action")[-1]["content"].startswith(taint.PRIVATE_PREFIX)


# ------------------------------------------------------------------ weekly work review
def test_the_work_review_reads_the_pc_and_cannot_rewrite_fred(journal, hermetic):
    brain = FakeBrain(WakingResult(ok=True, text="You shipped the ledger. One question."))
    review = run(work_review.work_review(brain, journal, CompanionConfig(), "server"))
    assert review.startswith("You shipped the ledger")
    call = brain.calls[0]
    assert call.purpose == "work-review" and not IDENTITY_TOOLS & call.gate.allowlist
    assert {"mcp__companion__read_file", "mcp__companion__run_command"} <= call.gate.allowlist
    assert set(call.mcp_servers) == {"companion"} and hermetic[0]["journal"] is journal
    assert events(journal, "outcome")[-1]["content"].startswith("Work review: You shipped")
    assert wakings(journal) == [("work-review", 1)]


def test_a_quiet_or_failed_work_review_says_nothing(journal):
    for reply in (WakingResult(ok=True, text="NOTHING_TO_REVIEW"),
                  WakingResult(ok=False, error="timeout"), WakingResult(ok=True, text="")):
        assert run(work_review.work_review(FakeBrain(reply), journal, CompanionConfig(),
                                           None)) is None
    assert events(journal, "outcome") == [] and len(wakings(journal)) == 3


# ------------------------------------------------------------------ the feeds
def _item(source: str, ext_id: str, score: float = 0.5) -> FeedItem:
    return FeedItem(source, ext_id, f"title {ext_id}", "summary", f"https://x/{ext_id}", "a", score)


def _gatherer(journal: Journal, monkeypatch, **settings) -> FeedGatherer:
    cfg = CompanionConfig()
    for name, value in {"arxiv_enabled": True, "github_feeds_enabled": True,
                        "web_feeds_enabled": True, "book_feeds_enabled": True,
                        "x_read_enabled": False, **settings}.items():
        setattr(cfg, name, value)
    g = FeedGatherer(cfg, journal)
    monkeypatch.setattr(g, "_fetch_arxiv", lambda: [_item("arxiv", "a1"), _item("arxiv", "a2")])
    monkeypatch.setattr(g, "_fetch_github", lambda: [_item("github", "g1")])
    monkeypatch.setattr(g, "_fetch_web", lambda: [_item("web", "w1")])
    monkeypatch.setattr(g, "_fetch_books", lambda: [_item("books", "b1")])
    return g


def test_gather_stores_each_item_once(journal, monkeypatch):
    g = _gatherer(journal, monkeypatch)
    assert run(g.gather()) == 5 and g.new_count() == 5
    assert run(g.gather()) == 0, "the same items again add nothing"
    assert g.new_count() == 5


def test_one_source_failing_does_not_stop_the_others(journal, monkeypatch):
    g = _gatherer(journal, monkeypatch)

    def down() -> list[FeedItem]:
        raise ConnectionError("arxiv is down")
    monkeypatch.setattr(g, "_fetch_arxiv", down)
    monkeypatch.setattr(g, "_fetch_books", down)
    assert run(g.gather()) == 2
    sources = {r["source"] for r in journal.conn.execute("SELECT source FROM feed_items")}
    assert sources == {"github", "web"}


def test_a_source_that_is_switched_off_is_not_asked(journal, monkeypatch):
    g = _gatherer(journal, monkeypatch, arxiv_enabled=False, book_feeds_enabled=False)

    def asked() -> list[FeedItem]:
        raise AssertionError("a source that is off was asked")
    monkeypatch.setattr(g, "_fetch_arxiv", asked)
    monkeypatch.setattr(g, "_fetch_books", asked)
    assert run(g.gather()) == 2


def test_paid_x_reads_stop_at_the_days_cap(journal, monkeypatch):
    g = _gatherer(journal, monkeypatch, x_read_enabled=True, x_follow_handles=["someone"],
                  x_read_daily_cap=5)
    budgets: list[int] = []

    def fetch_x(budget: int) -> tuple[list[FeedItem], int]:
        budgets.append(budget)
        paid = min(budget, 3)
        return [_item("x", f"x{len(budgets)}-{i}") for i in range(paid)], paid
    monkeypatch.setattr(g, "_fetch_x", fetch_x)
    run(g.gather())
    run(g.gather())
    run(g.gather())
    assert budgets == [5, 2], "three reads, then the two that were left, then none"
    assert g._x_reads_today() == 5


# ------------------------------------------------------------------ mail
def _mail(journal: Journal, monkeypatch, fetch) -> MailSense:
    cfg = CompanionConfig()
    cfg.mail_enabled = True
    sense = MailSense(cfg, journal)
    monkeypatch.setattr(sense, "_fetch_new_sync", fetch)
    return sense


def test_mail_that_is_switched_off_is_never_fetched(journal, monkeypatch):
    def fetch(cursor):
        raise AssertionError("mail is off")
    sense = _mail(journal, monkeypatch, fetch)
    sense.cfg.mail_enabled = False
    assert run(sense.poll()) == []


def test_the_first_poll_skips_history_and_later_ones_journal_each_mail(journal, monkeypatch):
    seen: list = []

    def fetch(cursor):
        seen.append(cursor)
        if cursor is None:
            return [MailItem(40, "old@x", "years of history", "d")], 40
        return [MailItem(41, "shop@x", "Your code is 123456", "d"),
                MailItem(42, "friend@x", "lunch?", "d")], 42
    sense = _mail(journal, monkeypatch, fetch)
    assert run(sense.poll()) == [] and events(journal, "mail") == []
    assert [m.uid for m in run(sense.poll())] == [41, 42]
    assert seen == [None, 40] and sense._get_cursor() == 42
    lines = events(journal, "mail")
    assert len(lines) == 2 and all(r["provenance"] == "mail-observed" for r in lines)
    assert "123456" not in lines[0]["content"], "a one-time code never reaches the journal"
    assert "lunch?" in lines[1]["content"]


def test_a_failed_poll_changes_nothing_and_a_refused_login_is_remembered(journal, monkeypatch):
    def broken(cursor):
        raise OSError("network unreachable")
    sense = _mail(journal, monkeypatch, broken)
    sense._set_cursor(40)
    assert run(sense.poll()) == [] and sense._get_cursor() == 40 and not sense.auth_failed

    def refused(cursor):
        raise RuntimeError("AUTHENTICATIONFAILED: invalid credentials")
    monkeypatch.setattr(sense, "_fetch_new_sync", refused)
    assert run(sense.poll()) == [] and sense.auth_failed
    monkeypatch.setattr(sense, "_fetch_new_sync", lambda cursor: ([], None))
    assert run(sense.poll()) == [] and not sense.auth_failed, "it recovers by itself"


def test_a_poll_that_hangs_is_given_up(journal, monkeypatch):
    monkeypatch.setattr(mail, "POLL_TIMEOUT", 0.05)

    def hangs(cursor):
        time.sleep(0.4)
        return [MailItem(50, "late@x", "too late", "d")], 50
    sense = _mail(journal, monkeypatch, hangs)
    sense._set_cursor(40)
    started = time.monotonic()
    assert run(sense.poll()) == []
    assert sense._get_cursor() == 40 and events(journal, "mail") == []
    assert time.monotonic() - started < 2
    assert feeds.FeedGatherer is FeedGatherer          # the module is used above, by name
