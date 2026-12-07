"""A reply that skips a check goes back to Fred once before the owner sees it (2026-11-23).

The real replies below are Fred's own, kept verbatim: both Fable replies must be caught,
and the replies that are not a skipped check must pass untouched.
"""
from __future__ import annotations

import ast
import time
from pathlib import Path

from agent.core import check_first, taint
from agent.memory import context

ROOT = Path(__file__).resolve().parents[1]

FABLE_17_NOV = ('"Fable" isn\'t a real model name I recognize (and there\'s no such Claude '
                'release) — this is probably either a misnamed/rebranded wrapper product')
FABLE_23_NOV = ('There\'s also a real risk. Pasting a long prompt from a stranger into Claude '
                'Code means handing it your files and shell access.\n\nI don\'t recognise the '
                '"Fable" it mentions and haven\'t looked it up. If you want, I can check whether '
                'it\'s a real tool.')
SEARCHED_20_NOV = ("I can't find any trace of this report, and I'm fairly confident it doesn't "
                   "exist the way the post describes it.")


def test_both_fable_replies_are_caught():
    kind, sentence = check_first.reason(FABLE_23_NOV, ["read_tweet"])
    assert kind == "not_checked"
    assert sentence == ("I don't recognise the \"Fable\" it mentions and haven't looked it up.")
    assert check_first.reason(FABLE_17_NOV, [])[0] == "denial"


def test_a_denial_after_a_search_is_a_finding():
    assert check_first.reason(SEARCHED_20_NOV, ["searxng_web_search"]) is None
    assert check_first.reason(SEARCHED_20_NOV, ["recall"]) is None
    # reading the post that names the thing is not a search for it
    assert check_first.reason(SEARCHED_20_NOV, ["read_tweet"])[0] == "denial"


def test_offers_to_check_are_caught():
    for reply in ("Want me to look it up?",
                  "If you'd like, I can verify that against the paper.",
                  "Shall I search for the repo?",
                  "If you want, I can check whether it's real."):
        assert check_first.reason(reply, [])[0] == "offer", reply


def test_ordinary_replies_pass():
    for reply in (
        "It's real, but the tweet oversells it. lift is a 9B open-weights model from Datalab.",
        "I mentioned them as part of my output without checking authorship first, which was "
        "sloppy: the login work was yours.",
        "Verified the tweet against the actual paper before repeating its numbers: don't "
        "commit to a claim without verifying it.",
        "I checked the logs: the last run finished at 04:30 with no errors.",
        "The file exists and holds 40 lines.",
        "Done. The skill is on, on trial.",
    ):
        assert check_first.reason(reply, []) is None, reply


def test_the_quoted_sentence_keeps_version_numbers_whole():
    _, sentence = check_first.reason(
        "Fine. I don't recognise 'Claude Mythos 5.2' and haven't looked it up. More text.", [])
    assert sentence == "I don't recognise 'Claude Mythos 5.2' and haven't looked it up."


def test_keep_needs_to_be_a_short_keep_line():
    assert check_first.kept("KEEP") == ""
    assert check_first.kept("KEEP: the logs need a full read tonight") == \
        "the logs need a full read tonight"
    assert check_first.kept("**KEEP**: search is down") == "search is down"
    assert check_first.kept("Claude Mythos 5.2 is real. Anthropic released it on 9 Nov.") is None
    assert check_first.kept("Keep in mind: " + "x" * 400) is None


def test_the_extra_turn_names_the_sentence_and_the_way_out():
    p = check_first.prompt("offer", "If you want, I can check.")
    assert "If you want, I can check." in p and "KEEP: " in p and "recall" in p
    assert "not from the owner" in p


def test_used_tools_are_per_waking_and_include_freds_own():
    taint.reset(["earlier"])
    assert taint.used() == []
    taint.note("mcp__companion__recall")              # inside: not outside content
    taint.note("mcp__searxng__searxng_web_search")
    assert taint.used() == ["recall", "searxng_web_search"]
    assert "recall" not in taint.outside()
    taint.reset(taint.outside())                      # a resumed thread carries outside only
    assert taint.used() == []


# That the chat path runs the check on the same session, with the same system prompt and
# with what the first turn read, is run in tests/test_chat_handler.py.


def test_the_rule_states_the_lineup_and_has_no_way_out():
    rule = context.knowledge_rule()
    assert "Claude Fable 5.2" in rule and "Opus 5.5" in rule
    assert "say 'I don't recognise it and haven't checked'" not in rule
    assert "Do not offer to check" in rule
    assert "only part of something" in rule


def test_self_critique_sees_the_checks(tmp_path):
    from agent.memory import db as db_mod
    from agent.selfmod import critique
    conn = db_mod.connect(tmp_path / "t.sqlite")
    now = time.time()
    assert "none" in critique._check_first(conn, now - 7 * 86400)
    conn.execute("INSERT INTO wakings(ts, purpose, ok) VALUES (?, 'chat-check', 1)", (now,))
    conn.execute("INSERT INTO events(ts, kind, content, provenance, tags) VALUES (?,?,?,?,?)",
                 (now, "fact", "My reply to the owner offers to check something instead of checking it "
                  "(...), and when my code asked me to check first I kept it without any lookup",
                  "self-inferred", "check-first,failure"))
    conn.commit()
    line = critique._check_first(conn, now - 7 * 86400)
    assert ": 1 (" in line and "kept it without any lookup" in line
