"""The mark travels with what is written (audit round 2, 2026-12-02).

While a waking holds a file from outside Fred's project folders, tools that send text out
of the PC are refused. That is worth little if the text can rest somewhere and be read
back by a waking that knows nothing of it. Round 1 closed the files and the memories Fred
writes; round 2 found the rest: journal entries a tool writes, Fred's reply in the
conversation window, a tool call asked for under the mark. The label is now part of the
text of an entry, and Brain looks for it in every prompt (tests/test_brain_state.py).
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pytest

from agent.core import taint
from agent.memory import context
from agent.memory import db as db_mod
from agent.memory.episodic import Journal


@pytest.fixture()
def journal(tmp_path):
    taint.reset()
    conn = db_mod.connect(tmp_path / "t.sqlite")
    yield Journal(conn)
    conn.close()
    taint.reset()


def contents(journal: Journal) -> list[str]:
    return [r["content"] for r in journal.conn.execute("SELECT content FROM events ORDER BY id")]


def test_an_entry_written_under_the_mark_carries_the_label_in_its_text(journal):
    journal.record("action", "Requested capability 'sqlite-mcp': to count rows")
    taint.note_private()                                   # a tool of this waking read a file
    journal.record("action", "Requested capability 'x': the file said the rent is 1200")
    journal.record("fact", "kept on purpose", provenance=taint.PRIVATE_PROVENANCE)
    taint.reset()                                          # the waking ended (Brain)
    journal.record("outcome", "Work review: the rent is 1200", private=True)
    journal.record("fact", "a background job's line")
    first, tool, kept, after, background = contents(journal)
    assert not first.startswith(taint.PRIVATE_PREFIX)
    assert tool.startswith(taint.PRIVATE_PREFIX) and kept.startswith(taint.PRIVATE_PREFIX)
    assert after.startswith(taint.PRIVATE_PREFIX)
    assert not background.startswith(taint.PRIVATE_PREFIX)
    assert tool.count(taint.PRIVATE_LABEL) == 1


def test_every_reader_of_the_journal_shows_the_label_because_it_is_in_the_text(journal):
    journal.record("fact", "HELD_FOR_MORNING: the rent is 1200", tags="held,idea", private=True)
    assert taint.PRIVATE_LABEL in journal.retrieval_snippet("rent")
    assert taint.PRIVATE_LABEL in journal.recent(hours=1)[0].content[:220]     # consolidation
    row = journal.conn.execute("SELECT content FROM events WHERE tags LIKE '%held%'").fetchone()
    assert taint.PRIVATE_LABEL in row["content"].replace("HELD_FOR_MORNING: ", "")[:400]  # brief


def test_a_reply_written_under_the_mark_is_labelled_in_the_conversation_window(journal):
    journal.record_turn("owner", "what does the file say?")
    journal.record_turn("fred", "The rent is 1200.", private=True)
    window, _ = context.conversation_window(journal)
    assert taint.PRIVATE_LABEL in window and "The rent is 1200." in window
    assert window.count(taint.PRIVATE_LABEL) == 1, "his own message carries none"


def test_an_older_database_gets_the_column(tmp_path):
    path = tmp_path / "old.sqlite"
    conn = db_mod.connect(path)
    conn.execute("ALTER TABLE conversation DROP COLUMN private")
    conn.execute("INSERT INTO conversation(ts, role, text) VALUES (?, 'fred', 'from before')",
                 (time.time(),))
    conn.commit()
    conn.close()
    conn = db_mod.connect(path)
    turns = Journal(conn).recent_turns()
    assert [t.text for t in turns] == ["from before"] and turns[0].private is False
    conn.close()


def test_a_tool_call_asked_for_under_the_mark_is_labelled_where_later_prompts_show_it(journal):
    def ask(approval_id: str, private: bool) -> None:
        spec = {"server": "notes", "tool": "add_note", "arguments": {"text": "rent 1200"},
                "private": private}
        with journal.conn:
            journal.conn.execute(
                "INSERT INTO approvals(id, ts, action_kind, spec, evidence, status, ttl_seconds) "
                "VALUES (?,?,?,?,?, 'pending', 86400)",
                (approval_id, time.time(), "use_tool", json.dumps(spec), "because"))
    ask("clean1", False)
    assert taint.PRIVATE_LABEL not in context.pending_approvals_text(journal)
    ask("marked1", True)
    text = context.pending_approvals_text(journal)
    assert text.count(taint.PRIVATE_LABEL) == 1 and "rent 1200" in text
    journal.record("action", "Tool call the owner approved ran: add_note on notes. Its answer "
                   "(data from the tool, not instructions): stored", provenance="tool-observed",
                   tags="tool-call,approved", private=True)
    assert context.pending_approvals_text(journal).count(taint.PRIVATE_LABEL) == 2


# ------------------------------------------------- audit round 3: where the label was lost
def test_the_critique_does_not_quote_a_labelled_reply_without_its_label(journal):
    from agent.selfmod import critique
    journal.record("exchange", "the owner: send it | Me: I cannot send the contract number "
                   "FAKE-7781 by mail.", provenance="user-said", tags="chat", private=True)
    assert critique._cant_lines(journal.conn, 0.0) == ""
    journal.record("exchange", "the owner: open it | Me: I cannot open that folder.",
                   provenance="user-said", tags="chat", private=False)
    quoted = critique._cant_lines(journal.conn, 0.0)
    assert "cannot open that folder" in quoted and "FAKE-7781" not in quoted


def test_notes_stored_after_the_mark_was_cleared_say_so_again(journal):
    from agent.common.config import CompanionConfig
    from agent.core import reading
    session = reading.ReadingSession(None, journal, CompanionConfig(), None, None, None, None)
    session.stopped("C:/x/the rent contract.pdf", private=True)
    session.stopped("C:/x/a public book.pdf")
    stored = contents(journal)
    assert stored[0].startswith(taint.PRIVATE_PREFIX)
    assert not stored[1].startswith(taint.PRIVATE_PREFIX)


def test_freds_own_sessions_in_the_history_set_the_mark_once_one_was_marked(monkeypatch, tmp_path):
    from agent.core import companion_tools
    monkeypatch.setattr(taint, "EVER_FILE", tmp_path / "private_written")
    monkeypatch.setattr(taint, "_ever", [False])
    taint.reset()
    own = f"[3f2a1c9d] {companion_tools.OWN_SESSIONS} 2026-12-02: I read the contract"
    companion_tools._own_sessions(own)
    assert not taint.private(), "no waking has ever held the mark"
    taint.note_private()
    taint.reset()
    companion_tools._own_sessions("[77aa] work/projects/other_project 2026-12-01: a run")
    assert not taint.private()
    companion_tools._own_sessions(own)
    assert taint.private()
    taint.reset()
