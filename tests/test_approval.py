"""Offline tests: the approval gate. A tap, or a plain word as the reply to a card; no ids.

2026-11-22, morning: every kind needed `CONFIRM <id>` typed exactly. All seven approvals
The owner wrote in three weeks missed that form, went to the model as chat, and 40 of 44
proposals expired. The owner: no typed codes; "approve" or "confirm" must be enough.

2026-11-22, same day: two rounds of an independent audit broke looser plain-word versions.
"Ok, I'll check it tomorrow" published an X post, "Cancel my alarm" denied a code change, a
pasted "Confirmed. Binance lists XYZ" merged one, and Fred could stage "the first message
after the card" itself (ask a question, then post a card quietly, so "Confirmed" lands on
it). So words now ACT only when the owner sends them as a Telegram reply to the proposal's card
and the whole message is the decision; everything else that reads as a decision gets buttons
and runs nothing. `reply_card` below is that reply. The real messages are the cases.
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pytest

from agent.core import approval as ap
from agent.core.approval import Broker, Gate, read_intent
from agent.memory import db as db_mod

pytestmark = pytest.mark.asyncio

# Whole-message decisions: sent as a reply to the card these act.
DIRECT = ["I confirm and approve", "Confirm {id}", "approve", "Approved.", "onayla", "Kabul",
          "please approve", "approve, thanks", "Confirmed."]
# The owner's longer real messages: never lost to the model again, answered with buttons.
NEEDS_A_TAP = [
    "I approve please share it.",                                       # 2026-11-03
    "All is approved, however you can be more creative, please check the repo on github "
    "related to hermes agent. Analyse whole repo carefully.",          # 2026-11-09
    "I approve the proposed skill for reading",                         # 2026-11-11
    "I approve all",                                                    # 2026-11-16
    "Approve, but not the post", "Don't approve the code, approve the skill",
    "I do not approve", "Confirmed. Binance lists XYZ tomorrow",
    "Approve. No.", "approve no", "approve - no", "Onaylıyorum ama dikkat et"]
# Second audit: a denial that contradicts itself, or is not sent as a reply to the card.
NOT_A_DENIAL = ["Deny yes", "Rejected, I'm going to sleep", "Reject: the market is weak",
                "reject - spam call again", "Reddet. Bugün piyasa kötü"]
# The audit's messages: everyday talk that the first version acted on.
ORDINARY = [
    "Ok, I'll check it tomorrow", "Ok, let me think about it", "ok, why?",
    "OK. What's the weather?", "Yes, I read it.", "Tamam, sonra bakarım",
    "sure, whatever you think", "Ok! Send me the full diff first",
    "Yes, but first tell me who it is for", "Ok but wait", "Cancel my alarm",
    "Cancel the research task", "Reject that paper's claim", "Decline the meeting",
    "No problem", "No worries, go ahead", "no idea", "confirm you got my file",
    "Should I approve this?", "Please fix the problem", "Please restage", "thanks",
    "what happens if I confirm", "approve and deny", "not ok",
    "Is this the best possible most efficient and smart solution?"]


class Sink:
    def __init__(self):
        self.cards = []

    async def __call__(self, text, buttons, approval_id=None):
        self.cards.append((text, buttons, approval_id))
        return True


@pytest.fixture()
def conn(tmp_path):
    c = db_mod.connect(tmp_path / "t.sqlite")
    yield c
    c.close()


async def _exec_ok(payload):
    return f"done:{payload.get('name')}"


async def _one(conn, kind="activate_skill", payload=None, **kw):
    sink = Sink()
    b = Broker(conn, sink, {kind: _exec_ok}, **kw)
    assert "approval requested" in await b.propose(kind, payload or {"name": "x"}, "evidence")
    return b, sink, sink.cards[0][2]


def status(conn, approval_id):
    return conn.execute("SELECT status FROM approvals WHERE id=?", (approval_id,)).fetchone()[0]


def one_row(approval_id):
    return [[("✅ Approve", f"apr:{approval_id}:y"), ("❌ Deny", f"apr:{approval_id}:n")]]


# ------------------------------------------------------------------ the card
async def test_every_card_has_buttons_and_reads_like_a_message(conn):
    for kind in ("activate_skill", "update_policy", "send_x_post", "code_change"):
        sink = Sink()
        b = Broker(conn, sink, {kind: _exec_ok})
        await b.propose(kind, {"name": "x", "text": "hello", "title": "Fix it"}, "because")
        card, buttons, approval_id = sink.cards[0]
        assert buttons == one_row(approval_id) and f"[{approval_id}]" in card
        assert "CONFIRM" not in card
        assert ("approved by a tap only" in card) == (kind == "send_x_post")
        assert ("runs Fred's new code on your PC" in card) == (kind == "code_change")
        assert ("publishes this on your X account" in card) == (kind == "send_x_post")
        assert ("reply to this card with just approve or deny" in card) == (kind != "send_x_post")


async def test_enricher_freezes_payload_and_card(conn):
    seen = {}

    async def exec_check(payload):
        seen.update(payload)
        return "ok"

    sink = Sink()
    b = Broker(conn, sink, {"activate_skill": exec_check},
               enrichers={"activate_skill": lambda p: ("[BODY SHOWN]", {**p, "content_sha256": "abc"})})
    await b.propose("activate_skill", {"name": "s"}, "the reason")
    card = sink.cards[0][0]
    assert "[BODY SHOWN]" in card and '"name"' not in card, "no JSON on the card"
    assert "Fred's reason: the reason" in card, "Fred's own wording is labelled as his"
    await b.approve(sink.cards[0][2])
    assert seen.get("content_sha256") == "abc"  # frozen hash reached the executor


async def test_a_code_change_waits_a_week_and_other_kinds_two_days(conn):
    b, _, cid = await _one(conn, "code_change", {"title": "Fix it"})
    assert conn.execute("SELECT ttl_seconds FROM approvals WHERE id=?", (cid,)).fetchone()[0] == 7 * 86400
    b2, _, xid = await _one(conn, "send_x_post", {"text": "hi"})
    assert conn.execute("SELECT ttl_seconds FROM approvals WHERE id=?", (xid,)).fetchone()[0] == 48 * 3600


# ------------------------------------------------------------------ buttons
async def test_a_tap_approves_or_denies_any_kind(conn):
    b, _, approval_id = await _one(conn, "update_policy", {"name": "p"})
    out = await b.handle_callback(f"apr:{approval_id}:y")
    assert "Approved and done" in out and "done:p" in out and status(conn, approval_id) == "executed"
    b, _, approval_id = await _one(conn, "send_x_post", {"text": "hi"})
    assert "Denied" in await b.handle_callback(f"apr:{approval_id}:n")
    assert status(conn, approval_id) == "denied"


# ------------------------------------------------------------------ plain words
@pytest.mark.parametrize("message", DIRECT)
async def test_a_plain_word_in_reply_to_the_card_approves(conn, message):
    b, _, approval_id = await _one(conn)
    out = await b.maybe_handle_text(message.format(id=approval_id), reply_card=approval_id)
    assert out is not None and out.acted and "Approved and done" in out.reply, message
    assert status(conn, approval_id) == "executed"


@pytest.mark.parametrize("message", DIRECT + NEEDS_A_TAP)
async def test_the_same_words_not_sent_as_a_reply_get_the_buttons_and_run_nothing(conn, message):
    """Typed on their own, even as the very next message after the card: Fred decides when
    cards appear, so "the newest message is a card" proves nothing about what the owner meant."""
    b, _, approval_id = await _one(conn)
    out = await b.maybe_handle_text(message.format(id=approval_id), reply_card=None)
    assert out is not None, "never lost to the model as chat"
    assert not out.acted and out.buttons == one_row(approval_id), message
    assert "please tap" in out.reply and status(conn, approval_id) == "pending"


@pytest.mark.parametrize("message", NEEDS_A_TAP)
async def test_longer_or_doubtful_messages_never_act_even_as_a_reply_to_the_card(conn, message):
    b, _, approval_id = await _one(conn)
    out = await b.maybe_handle_text(message, reply_card=approval_id)
    assert out is not None and not out.acted and out.buttons, message
    assert status(conn, approval_id) == "pending"


@pytest.mark.parametrize("message", ORDINARY)
@pytest.mark.parametrize("kind", ["send_x_post", "code_change"])
async def test_ordinary_talk_never_decides_anything(conn, message, kind):
    """The audit's cases, with the card as the newest message: the worst case for each."""
    b, _, approval_id = await _one(conn, kind, {"text": "a post", "title": "A change"})
    assert await b.maybe_handle_text(message, reply_card=approval_id) is None, message
    assert await b.maybe_handle_text(message) is None
    assert status(conn, approval_id) == "pending"


@pytest.mark.parametrize("message", NOT_A_DENIAL)
async def test_a_denial_acts_only_as_a_reply_to_the_card(conn, message):
    b, _, approval_id = await _one(conn, "code_change", {"title": "A change"})
    out = await b.maybe_handle_text(message)                 # typed on its own
    assert out is None or not out.acted, message
    assert status(conn, approval_id) == "pending", message
    if message == "Deny yes":                                # says two things: never acts
        out = await b.maybe_handle_text(message, reply_card=approval_id)
        assert not out.acted and status(conn, approval_id) == "pending"


async def test_with_nothing_waiting_an_approval_word_is_just_conversation(conn):
    b = Broker(conn, Sink(), {"activate_skill": _exec_ok})
    assert await b.maybe_handle_text("I approve") is None
    assert await b.maybe_handle_text("ok", reply_card="deadbeef") is None


@pytest.mark.parametrize("message", ["ok", "yes", "ok thanks", "tamam", "no", "yes please"])
async def test_a_bare_ok_or_no_never_decides_it_brings_the_buttons_back(conn, message):
    b, _, approval_id = await _one(conn)
    assert await b.maybe_handle_text(message) is None, "not a reply to a card: conversation"
    out = await b.maybe_handle_text(message, reply_card=approval_id)
    assert not out.acted and out.buttons == one_row(approval_id)
    assert status(conn, approval_id) == "pending"


async def test_a_public_post_is_never_approved_by_words(conn):
    b, _, post_id = await _one(conn, "send_x_post", {"text": "hello world"})
    for message in ("approve", f"approve {post_id}", "I confirm and approve", "approve all", "ok"):
        out = await b.maybe_handle_text(message, reply_card=post_id)
        assert out is not None and not out.acted and out.buttons, message
        assert status(conn, post_id) == "pending", message
    assert "Approved and done" in await b.handle_callback(f"apr:{post_id}:y")


async def test_what_he_writes_besides_the_decision_is_kept_for_fred(conn):
    b, _, approval_id = await _one(conn)
    out = await b.maybe_handle_text("Approve. Also look at the openclaw repository",
                                    reply_card=approval_id)
    assert out.rest == "Also look at the openclaw repository" and not out.acted
    out = await b.maybe_handle_text("approve, thanks", reply_card=approval_id)
    assert out.acted and out.rest == "" and out.approved


async def test_a_denial_in_reply_to_the_card_keeps_owners_reason_for_fred(conn):
    told = []

    async def on_denied(row, reason):
        told.append((row["id"], reason))

    b, _, approval_id = await _one(conn, on_denied=on_denied)
    out = await b.maybe_handle_text("deny, it breaks the morning brief", reply_card=approval_id)
    assert out.acted and "Denied" in out.reply and status(conn, approval_id) == "denied"
    assert told == [(approval_id, "it breaks the morning brief")]
    b, _, second = await _one(conn, "send_x_post", {"text": "t"}, on_denied=on_denied)
    await b.maybe_handle_text(f"DENY {second} too risky for now", reply_card=second)
    assert told[-1] == (second, "too risky for now"), "a post may be refused by words"
    b, _, third = await _one(conn, "code_change", {"title": "T"}, on_denied=on_denied)
    out = await b.maybe_handle_text("reject because it is too big")       # not a direct reply
    assert not out.acted and out.buttons and status(conn, third) == "pending"
    assert out.rest == "because it is too big"


# ------------------------------------------------------------------ several waiting
async def test_several_waiting_he_picks_with_one_tap(conn):
    sink = Sink()
    b = Broker(conn, sink, {"activate_skill": _exec_ok, "code_change": _exec_ok})
    await b.propose("activate_skill", {"name": "reading-tab"}, "e")
    await b.propose("code_change", {"title": "Remember the last turns", "name": "c"}, "e")
    skill_id, code_id = sink.cards[0][2], sink.cards[1][2]
    out = await b.maybe_handle_text("approve")
    assert "2 proposals are waiting" in out.reply and "1. turn on the skill" in out.reply
    assert out.buttons[0] == [("✅ Approve 1", f"apr:{skill_id}:y"), ("❌ Deny 1", f"apr:{skill_id}:n")]
    assert out.buttons[-1][0][0] == "✅ Approve all"
    assert status(conn, skill_id) == status(conn, code_id) == "pending", "nothing ran on a guess"
    # naming the kind narrows the buttons to it
    out = await b.maybe_handle_text("I approve the proposed skill for reading")
    assert out.buttons == one_row(skill_id) and status(conn, skill_id) == "pending"
    # the card he just got is the one "approve" answers
    out = await b.maybe_handle_text("approve", reply_card=code_id)
    assert out.acted and status(conn, code_id) == "executed" and status(conn, skill_id) == "pending"
    # naming another proposal than the card in front of him: buttons, not a guess
    await b.propose("code_change", {"title": "Second"}, "e")
    newest = sink.cards[-1][2]
    out = await b.maybe_handle_text(f"approve {skill_id}", reply_card=newest)
    assert not out.acted and out.buttons == one_row(skill_id)


async def test_approve_all_covers_exactly_the_rows_of_its_own_list(conn):
    sink = Sink()
    b = Broker(conn, sink, {"activate_skill": _exec_ok, "code_change": _exec_ok,
                            "send_x_post": _exec_ok})
    await b.propose("activate_skill", {"name": "s1"}, "e")
    await b.propose("activate_skill", {"name": "s2"}, "e")
    await b.propose("code_change", {"title": "CODE"}, "e")
    await b.propose("send_x_post", {"text": "a post"}, "e")
    s1, s2, code, post = (c[2] for c in sink.cards)
    out = await b.maybe_handle_text("approve the skills")          # a filtered list: two rows
    assert "2 proposals are waiting" in out.reply and len(out.buttons) == 3
    all_button = out.buttons[-1][0][1]
    assert all_button.startswith("apr:all:") and len(all_button.encode()) <= 64
    await b.deny(s2)
    await b.propose("activate_skill", {"name": "late"}, "e")       # proposed after the list
    late = sink.cards[-1][2]
    result = await b.handle_callback(all_button)
    assert status(conn, s1) == "executed" and result.count("Approved and done") == 1
    assert status(conn, code) == "pending", "the code change was not on that list"
    assert status(conn, late) == "pending", "neither was anything proposed later"
    assert status(conn, post) == "pending", "a public post is never part of 'all'"
    assert "already denied" in result, "what he decided meanwhile is reported, not redone"
    assert "out of date" in await b.handle_callback(all_button), "one use"
    assert "out of date" in await b.handle_callback("apr:all:y")
    # "I approve all" lists everything; its button covers what can be approved by 'all'
    out = await b.maybe_handle_text("I approve all", reply_card=late)
    assert not out.acted and "3 proposals are waiting" in out.reply
    assert (await b.handle_callback(out.buttons[-1][0][1])).count("Approved and done") == 2
    assert status(conn, post) == "pending"


async def test_the_gate_knows_while_an_approved_action_is_running(conn):
    import asyncio as _a
    seen = []

    async def slow(payload):
        seen.append(b.busy)
        await _a.sleep(0.01)
        return "ok"

    sink = Sink()
    b = Broker(conn, sink, {"code_change": slow})
    await b.propose("code_change", {"title": "T"}, "e")
    assert not b.busy
    await b.approve(sink.cards[0][2])
    assert seen == [True] and not b.busy, "the restart after a merge waits on this"


async def test_an_approval_cut_off_by_a_restart_is_marked_failed_at_boot(conn):
    b, _, approval_id = await _one(conn, "code_change", {"title": "T"})
    with conn:
        conn.execute("UPDATE approvals SET status='approved', resolved_ts=? WHERE id=?",
                     (time.time(), approval_id))
    assert [r["id"] for r in b.fail_interrupted()] == [approval_id]
    assert status(conn, approval_id) == "failed" and b.fail_interrupted() == []


# ------------------------------------------------------------------ lifecycle
async def test_deny_and_unknown(conn):
    b, _, approval_id = await _one(conn)
    assert "Denied" in await b.handle_callback(f"apr:{approval_id}:n")
    assert "already denied" in await b.handle_callback(f"apr:{approval_id}:y")
    assert "no proposal" in await b.handle_callback("apr:00000000:y")
    assert (await b.propose("nonexistent", {}, "e")).startswith("refused")
    assert await b.maybe_handle_text("hello there") is None
    out = await b.maybe_handle_text(f"confirm {approval_id}")
    assert "already denied" in out.reply and not out.acted, "a named proposal that is gone"
    # a reply to a card that is already decided says so, before anything else that waits
    await b.propose("activate_skill", {"name": "next"}, "e")
    out = await b.maybe_handle_text("approve", reply_card=approval_id)
    assert not out.acted and out.reply.index("already denied") < out.reply.index("please tap")


async def test_survives_restart(conn):
    _, _, approval_id = await _one(conn, payload={"name": "z"})
    # "restart": a brand-new broker over the same DB executes the persisted spec
    b2 = Broker(conn, Sink(), {"activate_skill": _exec_ok})
    out = await b2.handle_callback(f"apr:{approval_id}:y")
    assert "Approved and done" in out and "done:z" in out


async def test_expiry(conn):
    b, _, approval_id = await _one(conn)
    with conn:
        conn.execute("UPDATE approvals SET ts = ts - 9999999")
    assert "expired" in await b.handle_callback(f"apr:{approval_id}:y")
    assert status(conn, approval_id) == "expired" and b.expire_stale() == 0
    out = await b.maybe_handle_text("approve", reply_card=approval_id)
    assert "expired" in out.reply and not out.acted, "a reply to an expired card says so"
    assert await b.maybe_handle_text("approve") is None, "nothing is waiting: conversation"


async def test_no_double_execute_under_race(conn):
    import asyncio as _a
    calls = {"n": 0}

    async def exec_count(payload):
        calls["n"] += 1
        await _a.sleep(0.01)
        return "ok"

    sink = Sink()
    b = Broker(conn, sink, {"activate_skill": exec_count})
    await b.propose("activate_skill", {"name": "r"}, "e")
    approval_id = sink.cards[0][2]
    # a double tap, and a tap racing a typed "approve"
    outs = await _a.gather(b.handle_callback(f"apr:{approval_id}:y"),
                           b.handle_callback(f"apr:{approval_id}:y"),
                           b.maybe_handle_text("approve", reply_card=approval_id))
    assert calls["n"] == 1  # executed exactly once
    texts = [o if isinstance(o, str) else o.reply for o in outs if o is not None]
    assert sum("Approved and done" in t for t in texts) == 1


async def test_a_failed_run_is_reported_in_plain_words_and_recorded(conn):
    async def boom(payload):
        raise RuntimeError("tests failed (3 failed)")

    sink = Sink()
    b = Broker(conn, sink, {"code_change": boom})
    await b.propose("code_change", {"title": "T"}, "e")
    out = await b.handle_callback(f"apr:{sink.cards[0][2]}:y")
    assert "did not go through" in out and "3 failed" in out and "RuntimeError" not in out
    assert status(conn, sink.cards[0][2]) == "failed"


async def test_pending_proposals_do_not_pile_up(conn):
    """The owner once had 7 unanswered X-post approvals queued — back-pressure prevents that."""
    sink = Sink()
    b = Broker(conn, sink, {"send_x_post": _exec_ok})
    assert "approval requested" in await b.propose("send_x_post", {"text": "a"}, "e")
    assert "approval requested" in await b.propose("send_x_post", {"text": "b"}, "e")
    third = await b.propose("send_x_post", {"text": "c"}, "e")
    assert "refused" in third and "waiting on the owner" in third and "withdraw" in third
    # Answering one frees a slot again.
    await b.deny(sink.cards[0][2])
    assert "approval requested" in await b.propose("send_x_post", {"text": "d"}, "e")


async def test_fred_can_withdraw_its_own_proposal(conn):
    told = []

    async def on_denied(row, reason):
        told.append(reason)

    b, _, approval_id = await _one(conn, "code_change", {"title": "v1"}, on_denied=on_denied)
    out = await b.withdraw(approval_id, "v2 replaces it")
    assert out.startswith("withdrawn") and status(conn, approval_id) == "withdrawn"
    assert told == ["withdrawn by Fred: v2 replaces it"]
    assert "already withdrawn" in await b.handle_callback(f"apr:{approval_id}:y"), "the old card is dead"
    assert (await b.withdraw(approval_id)).startswith("refused")


async def test_the_daily_reminder_lists_what_waits(conn):
    sink = Sink()
    b = Broker(conn, sink, {"activate_skill": _exec_ok, "code_change": _exec_ok})
    assert b.reminder() is None
    await b.propose("activate_skill", {"name": "reading-tab"}, "e")
    await b.propose("code_change", {"title": "Remember the last turns"}, "e")
    text, buttons = b.reminder()
    assert "1. turn on the skill 'reading-tab'" in text and "2. code change: Remember" in text
    assert len(buttons) == 3


# ------------------------------------------------------------------ what Fred sees
async def test_pending_backlog_is_visible_to_fred(conn):
    """Fred must SEE its outstanding proposals, or it re-proposes them blind."""
    from agent.memory.context import pending_approvals_text
    from agent.memory.episodic import Journal
    sink = Sink()
    b = Broker(conn, sink, {"send_x_post": _exec_ok})
    await b.propose("send_x_post", {"text": "visible draft"}, "e")
    text = pending_approvals_text(Journal(conn))
    assert "waiting on the owner" in text and "visible draft" in text
    assert "Do NOT re-propose" in text


async def test_fred_sees_what_was_decided_and_is_told_not_to_guess(conn):
    from agent.memory.context import pending_approvals_text
    from agent.memory.episodic import Journal
    assert pending_approvals_text(None) == ""
    quiet = pending_approvals_text(Journal(conn))
    assert "nothing was approved" in quiet and "waiting on the owner" not in quiet
    b, _, approval_id = await _one(conn, "code_change", {"title": "Remember the last turns"})
    await b.approve(approval_id)
    text = pending_approvals_text(Journal(conn))
    assert "Decided in the last three days" in text
    assert "Remember the last turns: approved by the owner and carried out" in text


# ------------------------------------------------------------------ reading his words
async def test_read_intent_on_single_messages():
    ids = {"8db9c12f"}
    assert read_intent("onayla", ids).verdict == "approve"
    assert read_intent("no", ids).explicit is False
    assert read_intent("reject the post", ids).kinds == {"send_x_post"}
    assert read_intent("approve 8db9c12f.", ids).ids == ("8db9c12f",)
    assert read_intent("deny, it breaks the tests", ids).rest == "it breaks the tests"
    assert read_intent("Approve, but not the post", ids).doubtful
    assert read_intent("I do not approve", ids).doubtful
    assert read_intent("", ids) is None and read_intent("8db9c12f", ids) is None
    assert read_intent("cancel", ids) is None and read_intent("decline", ids) is None


async def test_gate_denies_and_counts():
    g = Gate(allowlist=frozenset({"ok_tool"}))
    allow = await g.can_use_tool("ok_tool", {}, None)
    deny = await g.can_use_tool("evil_tool", {}, None)
    assert type(allow).__name__ == "PermissionResultAllow"
    assert type(deny).__name__ == "PermissionResultDeny" and g.denied_count == 1


async def test_no_typed_code_is_asked_for_anywhere():
    for rel in ("agent/core/approval.py", "agent/selfmod/code_change.py"):
        src = (Path(ap.__file__).resolve().parents[2] / rel).read_text(encoding="utf-8")
        assert "reply exactly" not in src and "approve by typing" not in src


async def test_overlapping_proposals_cannot_pass_the_waiting_limit(conn):
    """Load test 2026-11-29: the limit was read before the second reader was asked, so twenty
    proposals that overlapped all got through, and each one asked for a reading."""
    import asyncio

    from agent.core import approval as approval_mod

    asked = []

    async def slow_reader(kind, payload, evidence):
        asked.append(payload["name"])
        await asyncio.sleep(0.02)
        return {"verdict": "allow", "reason": "fine", "tested": True, "model": "stub"}

    sink = Sink()
    b = Broker(conn, sink, {"code_change": _exec_ok}, reviewer=slow_reader)
    out = await asyncio.gather(*[b.propose("code_change", {"name": f"n{i}"}, "why") for i in range(20)])
    waiting = conn.execute("SELECT COUNT(*) FROM approvals WHERE status='pending'").fetchone()[0]
    assert waiting == approval_mod.MAX_PENDING_PER_KIND
    assert len(sink.cards) == approval_mod.MAX_PENDING_PER_KIND
    assert len(asked) == approval_mod.MAX_PENDING_PER_KIND      # no reading for a refused one
    assert sum("already have" in o for o in out) == 20 - approval_mod.MAX_PENDING_PER_KIND

