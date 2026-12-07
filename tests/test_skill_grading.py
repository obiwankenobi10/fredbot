"""Fred does not grade his own skills (Gemini review P-06, T-07; the design decision 2026-12-02).

Fred had said it himself: "I grade myself. Every result I've logged for my skills says
helped." A grade now comes from code (how the waking that used the skill ended) or from
The owner (Keep, Off, Undo). Fred's own word is a note; only his "failed" still counts.
"""
from __future__ import annotations

import asyncio
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pytest

from agent.common import paths
from agent.core.approval import Broker
from agent.memory import db as db_mod
from agent.memory.episodic import Journal
from agent.selfmod import critique, skills

TEXT = ("# look-first\n\nUse before answering a factual question: look it up first.\n\n"
        "1. Search for it.\n2. Read the first result.\n3. Answer from what you read.\n")
DAY = 86400


@pytest.fixture()
def conn(tmp_path, monkeypatch):
    monkeypatch.setattr(paths, "SKILL_DRAFTS_DIR", tmp_path / "drafts")
    monkeypatch.setattr(paths, "SKILLS_ACTIVE_DIR", tmp_path / "active")
    paths.SKILL_DRAFTS_DIR.mkdir()
    paths.SKILLS_ACTIVE_DIR.mkdir()
    monkeypatch.setattr(skills.blocks, "_commit", lambda *a, **k: True)   # no git in tests
    c = db_mod.connect(tmp_path / "g.sqlite")
    yield c
    c.close()


def switch_on(conn, name: str = "look-first", how_auto: bool = True, days_ago: float = 0) -> None:
    text = TEXT.replace("look-first", name)
    (paths.SKILL_DRAFTS_DIR / f"{name}.md").write_text(text, encoding="utf-8")
    skills.record_draft(conn, name, text, [])
    spec = skills.enrich(conn, {"name": name})[1]
    skills.switch_on(conn, {**spec, "applied_without_asking": how_auto})
    if days_ago:
        with conn:
            conn.execute("UPDATE skills SET on_ts=? WHERE name=?",
                         (time.time() - days_ago * DAY, name))


def status(conn, name: str = "look-first") -> str:
    return conn.execute("SELECT status FROM skills WHERE name=?", (name,)).fetchone()[0]


def use(conn, name: str = "look-first", *, ok: bool = True, denied: int = 0,
        days_ago: float = 0) -> None:
    """Open the skill in a waking and let that waking end."""
    skills.open_skill(conn, name)
    Journal(conn).record_waking("explore", ok, 0.1, 100, 10, denied)
    if days_ago:
        with conn:
            conn.execute("UPDATE skill_uses SET ts=? WHERE id=(SELECT MAX(id) FROM skill_uses)",
                         (time.time() - days_ago * DAY,))


# ------------------------------------------------------------------ who writes the grade
def test_the_waking_that_used_a_skill_grades_it_not_fred(conn):
    switch_on(conn)
    use(conn, ok=True)
    use(conn, ok=True, denied=2)
    use(conn, ok=False)
    verdicts = [r[0] for r in conn.execute("SELECT verdict FROM skill_uses ORDER BY id")]
    assert verdicts == ["passed", "unjudged", "failed"]
    row = conn.execute("SELECT uses, helped, failed FROM skills").fetchone()
    assert row[:] == (3, 1, 1)
    assert all(r[0] == "code" for r in conn.execute("SELECT by FROM skill_uses"))


def test_a_use_is_not_graded_while_its_waking_still_runs(conn):
    switch_on(conn)
    skills.open_skill(conn, "look-first")
    Journal(conn).record_waking("review", True, 0.01, 0, 0, 0)      # the second reader, mid-waking
    assert conn.execute("SELECT verdict FROM skill_uses").fetchone()[0] == ""
    Journal(conn).record_waking("chat", True, 0.1, 100, 10, 0)
    assert conn.execute("SELECT verdict FROM skill_uses").fetchone()[0] == "passed"


def test_freds_helped_is_a_note_and_his_failed_still_counts(conn):
    switch_on(conn)
    skills.open_skill(conn, "look-first")
    for _ in range(5):
        said, _line = skills.outcome(conn, "look-first", "helped", "it was great")
        assert "counted by code" in said
    row = conn.execute("SELECT helped, failed FROM skills").fetchone()
    assert row[:] == (0, 0)
    assert "1 of 2" in skills.outcome(conn, "look-first", "failed", "it made things worse")[0]
    assert conn.execute("SELECT verdict, by FROM skill_uses").fetchone()[:] == ("failed", "fred")


def test_a_grading_fault_never_breaks_the_ledger(conn, monkeypatch):
    monkeypatch.setattr(skills, "grade_uses", lambda *a, **k: 1 / 0)
    Journal(conn).record_waking("explore", True, 0.1, 100, 10, 0)
    assert conn.execute("SELECT COUNT(*) FROM wakings").fetchone()[0] == 1


# ------------------------------------------------------------------ how a trial ends
def test_a_trial_ends_well_only_on_three_good_uses_on_three_days(conn):
    switch_on(conn, days_ago=5)
    use(conn, days_ago=4)
    use(conn, days_ago=4)
    use(conn, days_ago=4)
    skills.housekeeping(conn)
    assert status(conn) == "trial", "three good uses on ONE day are not enough"
    use(conn, days_ago=2)
    skills.housekeeping(conn)
    assert status(conn) == "trial", "two days"
    use(conn)
    skills.housekeeping(conn)
    assert status(conn) == "active"


def test_one_failed_use_keeps_a_trial_from_ending_well(conn):
    switch_on(conn, days_ago=6)
    for days in (5, 3, 1):
        use(conn, days_ago=days)
    use(conn, ok=False)
    skills.housekeeping(conn)
    assert status(conn) == "trial"


def test_failures_code_counted_switch_a_skill_off(conn):
    switch_on(conn)
    use(conn, ok=False)
    assert skills.housekeeping(conn) == [] and skills.is_on("look-first")
    use(conn, ok=False)
    told = skills.housekeeping(conn)
    assert told == ["📕 My skill 'look-first' switched itself off after 2 failures. It is "
                    "kept as a draft."]
    assert status(conn) == "off" and not skills.is_on("look-first")


# ------------------------------------------------------------------ the owner's Keep
def test_a_trial_code_cannot_settle_is_put_to_owner_once(conn):
    switch_on(conn, days_ago=15)
    use(conn, denied=1, days_ago=10)                      # used, but nothing code could confirm
    assert skills.keep_due(conn) == ["look-first"]
    card, frozen = skills.keep_card(conn, {"name": "look-first"})
    assert "on trial for 15 days" in card and "1 uses, 0 went well, 0 failed, 1 could not be judged" in card
    assert "look it up first" in card and frozen["name"] == "look-first"
    skills.keep_asked(conn, "look-first")
    assert skills.keep_due(conn) == []


def test_a_young_trial_and_a_skill_owner_switched_on_himself_are_not_asked_about(conn):
    switch_on(conn, days_ago=13)
    switch_on(conn, "his-own", how_auto=False, days_ago=40)
    assert skills.keep_due(conn) == []


def _broker(conn, sent: list[str]) -> Broker:
    async def send(text, buttons, approval_id=None):
        sent.append(text)
        return True

    async def keep(payload):
        return skills.keep(conn, payload["name"])

    async def on_denied(row, reason):
        import json
        skills.switch_off(conn, json.loads(row["spec"])["name"],
                          "the owner did not keep it after its trial")

    return Broker(conn, send, {skills.KEEP_KIND: keep},
                  enrichers={skills.KEEP_KIND: lambda p: skills.keep_card(conn, p)},
                  on_denied=on_denied)


def test_keep_makes_it_stay_and_deny_switches_it_off(conn):
    sent: list[str] = []
    broker = _broker(conn, sent)
    switch_on(conn, days_ago=15)
    switch_on(conn, "other-one", days_ago=15)
    for name in skills.keep_due(conn):
        out = asyncio.run(broker.propose(skills.KEEP_KIND, {"name": name}, "its trial is over"))
        assert out.startswith("approval requested")
        skills.keep_asked(conn, name)
    assert "keep the skill 'look-first' on after its trial" in sent[0]
    assert "Approving keeps this skill on" in sent[0] and "It waits 7 days" in sent[0]
    ids = {r["spec"]: r["id"] for r in conn.execute("SELECT id, spec FROM approvals")}
    keep_id = next(i for spec, i in ids.items() if "look-first" in spec)
    off_id = next(i for spec, i in ids.items() if "other-one" in spec)
    assert "stays on" in asyncio.run(broker.approve(keep_id))
    asyncio.run(broker.deny(off_id))
    assert status(conn) == "active" and skills.is_on("look-first")
    assert status(conn, "other-one") == "off" and not skills.is_on("other-one")
    assert "switched off before" in skills.enrich(conn, {"name": "other-one"})[1]["hold"]


def test_without_his_keep_the_skill_goes_back_to_a_draft(conn):
    switch_on(conn, days_ago=24)
    skills.keep_asked(conn, "look-first", now=time.time() - 8 * DAY)     # asked, never answered
    told = skills.housekeeping(conn)
    assert told == ["📕 My skill 'look-first' ended its trial without proof that it works "
                    "and without your Keep, so it is a draft again."]
    assert not skills.is_on("look-first") and status(conn) == "off"


def test_while_his_card_still_waits_nothing_happens(conn):
    sent: list[str] = []
    broker = _broker(conn, sent)
    switch_on(conn, days_ago=20)
    asyncio.run(broker.propose(skills.KEEP_KIND, {"name": "look-first"}, "its trial is over"))
    skills.keep_asked(conn, "look-first", now=time.time() - 8 * DAY)
    assert skills.housekeeping(conn) == [] and skills.is_on("look-first")


def test_fred_cannot_ask_to_keep_his_own_skill():
    from agent.core import companion_tools
    source = Path(companion_tools.__file__).read_text(encoding="utf-8")
    assert 'if kind == "keep_skill":' in source      # the tool refuses the kind (run live)


def test_the_status_line_shows_codes_count(conn):
    switch_on(conn)
    use(conn)
    use(conn, ok=False)
    assert skills.status_line(conn) == "skills on: look-first (trial, 2 uses, 1 went well, 1 failed)"


# ------------------------------------------------------------------ P-13: commitments
def test_a_withdrawn_or_failed_proposal_keeps_no_commitment(conn):
    now = time.time()
    row = {"kind": "code_change", "target": "boundary-write", "ts": now - 100, "due_ts": now + 100}
    action, key = critique._DELIVERY["code_change"]
    for status_, kept in (("withdrawn", False), ("failed", False), ("pending", True),
                          ("denied", True), ("executed", True)):
        with conn:
            conn.execute("DELETE FROM approvals")
            conn.execute(
                "INSERT INTO approvals(id, ts, action_kind, spec, evidence, status, ttl_seconds, "
                "review) VALUES ('ab12cd34', ?, ?, ?, 'why', ?, 600, '')",
                (now, action, '{"%s": "boundary-write"}' % key, status_))
        assert (critique._delivered(conn, row) == "ab12cd34") is kept, status_
