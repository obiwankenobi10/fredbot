"""search_history / read_session: the owner's Claude Code conversations, text only.

2026-11-16: the owner asked Fred to read his session history; the transcripts sit outside
Fred's jail and their tool output carries secrets. Fake transcripts in a scratch folder
and a scratch index only: the real ~/.claude/projects is never touched here.
"""
from __future__ import annotations

import asyncio
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import pytest

from agent.actions import session_history as sh

CWD = str(Path.home()) + r"\Desktop\projects\WORK"
SECRET = "ghp_" + "A1b2C3d4E5f6G7h8I9j0K1l2M3n4"


def user(text: str, n: int, **extra) -> dict:
    return {"type": "user", "uuid": f"u{n}", "timestamp": f"2026-11-0{n % 9 + 1}T10:00:00Z",
            "cwd": CWD, "entrypoint": "claude-desktop",
            "message": {"role": "user", "content": text}, **extra}


def claude(text: str, n: int) -> dict:
    return {"type": "assistant", "uuid": f"a{n}", "timestamp": f"2026-11-0{n % 9 + 1}T10:01:00Z",
            "cwd": CWD, "entrypoint": "claude-desktop",
            "message": {"role": "assistant", "content": [{"type": "text", "text": text}]}}


def write(path: Path, records: list[dict], mode: str = "w") -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open(mode, encoding="utf-8") as fh:
        for r in records:
            fh.write(json.dumps(r) + "\n")


@pytest.fixture()
def world(tmp_path, monkeypatch):
    root = tmp_path / "projects"
    monkeypatch.setattr(sh, "PROJECTS_DIR", root)
    monkeypatch.setattr(sh, "INDEX_FILE", tmp_path / "state" / "history.sqlite")
    kb = root / "C--WORK" / "aaaa1111-0000-0000-0000-000000000001.jsonl"
    write(kb, [
        {"type": "custom-title", "customTitle": "KB redesign", "sessionId": "aaaa1111"},
        user("<system-reminder>ignore me REMINDERWORD</system-reminder>The extractor should "
             f"read the mind of the chessmaster, not only his moves. my key is {SECRET}", 1),
        {"type": "assistant", "uuid": "t1", "timestamp": "2026-11-02T10:00:30Z",
         "entrypoint": "claude-desktop",
         "message": {"content": [{"type": "tool_use", "name": "Bash",
                                  "input": {"command": "TOOLINPUTWORD"}}]}},
        {"type": "user", "uuid": "r1", "timestamp": "2026-11-02T10:00:40Z",
         "entrypoint": "claude-desktop", "message": {"content": [
             {"type": "tool_result", "tool_use_id": "x", "content": "TOOLOUTPUTWORD " + SECRET}]}},
        user("<local-command-caveat>Caveat METAWORD</local-command-caveat>", 2, isMeta=True),
        claude("A macro pass reads the whole source for strategy and plans.", 3),
        {"type": "assistant", "uuid": "th", "timestamp": "2026-11-04T10:00:00Z",
         "entrypoint": "claude-desktop",
         "message": {"content": [{"type": "thinking", "thinking": "THINKINGWORD"}]}},
        user("This session is being continued. Summary: tacit knowledge study", 4,
             isCompactSummary=True),
    ])
    fred = root / "C--companion" / "bbbb2222-0000-0000-0000-000000000002.jsonl"
    write(fred, [{**user("FREDWAKINGWORD chessmaster", 5), "entrypoint": "sdk-py"}])
    sub = root / "C--WORK" / "aaaa1111-0000-0000-0000-000000000001" / "subagents" / "agent-x.jsonl"
    write(sub, [user("SUBAGENTWORD", 6)])
    return root, kb


def call(fn, **args) -> str:
    return asyncio.run(fn(args))


# ------------------------------------------------------------------ what is indexed
def test_only_owners_words_and_claudes_replies_are_searchable(world):
    out = call(sh.search_tool, query="chessmaster")
    assert out.startswith(sh.HEADER)
    assert "the owner:" in out and "«chessmaster»" in out and "KB redesign" in out
    assert "session aaaa1111 turn 0" in out
    for hidden in ("REMINDERWORD", "TOOLINPUTWORD", "TOOLOUTPUTWORD", "METAWORD",
                   "THINKINGWORD", "FREDWAKINGWORD", "SUBAGENTWORD"):
        assert "no matches" in call(sh.search_tool, query=hidden), hidden


def test_secrets_never_reach_the_index(world, tmp_path):
    call(sh.search_tool, query="anything")
    raw = b"".join(p.read_bytes() for p in (tmp_path / "state").iterdir())
    assert SECRET.encode() not in raw
    assert sh.MASK in call(sh.read_tool, session="aaaa1111")


@pytest.mark.parametrize("text", [
    "token=" + "abcdEFGH12345678", "sk-ant-api03-" + "x" * 30, "Bearer " + "y" * 30,
    "-----BEGIN RSA PRIVATE KEY-----\nMIIE\n-----END RSA PRIVATE KEY-----",
    "1234567890:AA" + "z" * 33, "github_pat_" + "Q" * 30])
def test_secret_shapes_are_masked(text):
    assert sh.MASK in sh.mask_secrets(text) and text not in sh.mask_secrets(text)


def test_summaries_are_kept_and_labelled(world):
    out = call(sh.search_tool, query="tacit")
    assert "summary:" in out


# ------------------------------------------------------------------ search behaviour
def test_words_match_as_prefixes_and_fall_back_to_any_word(world):
    assert "«chessmaster»" in call(sh.search_tool, query="chess")
    out = call(sh.search_tool, query="chess zebra")
    assert "no turn had every word" in out and "chessmaster" in out


@pytest.mark.parametrize("query", ['AND (', '"unclosed', "NEAR(a b)", "a* OR -b", "x:y"])
def test_odd_queries_do_not_break_the_search(world, query):
    out = call(sh.search_tool, query=query)
    assert not out.startswith("refused: fts5") and "Traceback" not in out


def test_filters_and_the_session_list(world):
    assert "no matches" in call(sh.search_tool, query="chessmaster", project="crypto")
    assert "no matches" in call(sh.search_tool, query="chessmaster", since="2026-12-01")
    listing = call(sh.search_tool)
    assert "Sessions, newest first" in listing and "aaaa1111" in listing
    assert "bbbb2222" not in listing
    assert call(sh.search_tool, query="chessmaster", since="last week").startswith("refused:")


# ------------------------------------------------------------------ reading
def test_read_session_pages(world, monkeypatch):
    root, kb = world
    write(kb, [claude(f"reply number {i} " + "w" * 300, 10 + i) for i in range(40)], mode="a")
    monkeypatch.setattr(sh, "PAGE_CHARS", 2000)
    first = call(sh.read_tool, session="aaaa1111")
    assert "KB redesign" in first and "[#0 " in first and "continue with from_turn=" in first
    nxt = int(first.split("from_turn=")[1].split(")")[0])
    later = call(sh.read_tool, session="aaaa1111", from_turn=nxt)
    assert f"[#{nxt} " in later


@pytest.mark.parametrize("session", ["", "aa", "zzzzzzzz", "'; DROP TABLE turns; --"])
def test_bad_session_ids_are_refused(world, session):
    assert call(sh.read_tool, session=session).startswith("refused:")


# ------------------------------------------------------------------ incremental index
def test_appended_lines_are_picked_up_and_half_lines_wait(world):
    root, kb = world
    call(sh.search_tool)
    with kb.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(claude("NEWWORD arrived", 30)) + "\n")
        fh.write(json.dumps(claude("HALFWORD", 31))[:25])          # still being written
    assert "NEWWORD" in call(sh.search_tool, query="NEWWORD")
    assert "no matches" in call(sh.search_tool, query="HALFWORD")
    with kb.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(claude("HALFWORD", 31))[25:] + "\n")
    assert "HALFWORD" in call(sh.search_tool, query="HALFWORD")


def test_text_outlives_the_transcript_file(world):
    root, kb = world
    call(sh.search_tool)
    kb.unlink()                                   # Claude Code's 30-day cleanup
    out = call(sh.search_tool, query="chessmaster")
    assert "chessmaster" in out and "file deleted; text kept" in out


def test_a_time_budget_leaves_the_rest_for_later(world, monkeypatch):
    monkeypatch.setattr(sh, "REFRESH_BUDGET", -1.0)
    out = call(sh.search_tool, query="chessmaster")
    assert "index still catching up" in out
    monkeypatch.setattr(sh, "REFRESH_BUDGET", 20.0)
    assert "chessmaster" in call(sh.search_tool, query="chessmaster")


# ------------------------------------------------------------------ privacy and machinery
def test_background_agent_reports_are_not_owners_words(world):
    root, kb = world
    write(kb, [user("<task-notification><summary>AGENTREPORTWORD</summary>"
                    "</task-notification>", 40),
                user("<cross-session-message from=x>OTHERSESSIONWORD</cross-session-message>"
                     "and my own NOTEWORD", 41)], mode="a")
    assert "no matches" in call(sh.search_tool, query="AGENTREPORTWORD")
    assert "no matches" in call(sh.search_tool, query="OTHERSESSIONWORD")
    assert "the owner:" in call(sh.search_tool, query="NOTEWORD")


def test_private_matters_stay_out_and_are_forgotten_when_excluded(world, monkeypatch):
    root, kb = world
    private = root / "C--Users-owner-personal-matters-house-rental" / "cccc3333-0.jsonl"
    write(private, [user("RENTALWORD invoice", 7)])
    assert "no matches" in call(sh.search_tool, query="RENTALWORD")
    monkeypatch.setattr(sh, "EXCLUDED_FOLDERS", ())
    assert "RENTALWORD" in call(sh.search_tool, query="RENTALWORD"), "opt-in works"
    monkeypatch.setattr(sh, "EXCLUDED_FOLDERS", ("personal-matters",))
    assert "no matches" in call(sh.search_tool, query="RENTALWORD"), "opt-out forgets"


def test_new_cleaning_rules_reclean_the_index_without_losing_deleted_sessions(world):
    root, kb = world
    call(sh.search_tool)
    conn = sh.connect()
    conn.execute("INSERT INTO turns(session, ts, role, text, uuid) VALUES "
                 "('aaaa1111-0000-0000-0000-000000000001', '2026-11-03', 'user', "
                 "'<task-notification>OLDRULEWORD</task-notification>', 'old1')")
    conn.execute("PRAGMA user_version=1")
    conn.commit()
    conn.close()
    kb.unlink()
    assert "no matches" in call(sh.search_tool, query="OLDRULEWORD")
    assert "chessmaster" in call(sh.search_tool, query="chessmaster"), "archive kept"


# ------------------------------------------------------------------ wiring
def test_chat_and_free_wakings_have_the_tools_and_risky_wakings_do_not():
    from agent.core.attention import FREE_TOOLS
    from agent.core.companion_tools import HISTORY_TOOL_NAMES
    from agent.selfmod.critique import CRITIQUE_TOOLS
    from agent.senses.research import RESEARCH_TOOL_ALLOWLIST
    assert HISTORY_TOOL_NAMES <= FREE_TOOLS
    assert not HISTORY_TOOL_NAMES & set(RESEARCH_TOOL_ALLOWLIST), "web-reading wakings: no"
    assert not HISTORY_TOOL_NAMES & CRITIQUE_TOOLS
    from agent.core.chat import CHAT_ALLOWLIST
    assert HISTORY_TOOL_NAMES <= CHAT_ALLOWLIST
    tools = (ROOT / "agent" / "core" / "companion_tools.py").read_text(encoding="utf-8")
    assert "github_read, search_history, read_session," in tools
