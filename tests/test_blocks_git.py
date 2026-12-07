"""A commit of Fred's memory or skill files says whether git took it (Gemini review P-09, T-05).

Until 2026-12-02 git's answer was not looked at, and every test replaced the commit with a
dummy, so nothing ever ran it. Here it runs against a real scratch repository.
"""
from __future__ import annotations

import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pytest

from agent.common import paths
from agent.memory import blocks, db as db_mod
from agent.selfmod import skills


def _git(repo: Path, *args: str) -> str:
    out = subprocess.run(["git", "-c", "user.name=t", "-c", "user.email=t@t", *args],
                         cwd=str(repo), capture_output=True, text=True, check=True)
    return out.stdout


@pytest.fixture()
def repo(tmp_path, monkeypatch):
    home = tmp_path / "fredhome"
    home.mkdir()
    _git(home, "init", "-q")
    (home / "README.md").write_text("start\n", encoding="utf-8")
    _git(home, "add", "README.md")
    _git(home, "commit", "-q", "-m", "first")
    monkeypatch.setattr(paths, "HOME", home)
    monkeypatch.setattr(blocks.time, "sleep", lambda s: None)
    return home


def test_a_commit_that_works_says_so_and_is_in_the_history(repo):
    goals = repo / "GOALS.md"
    goals.write_text("read more\n", encoding="utf-8")
    assert blocks._commit(goals, "brain update via tool", "A") is True
    assert "self-change(class=A): GOALS.md" in _git(repo, "log", "--oneline", "-1")
    assert blocks._commit(goals, "nothing changed", "A") is True      # nothing to record
    assert _git(repo, "status", "--porcelain").strip() == ""


def test_a_locked_index_is_retried_and_then_reported_not_hidden(repo, caplog):
    goals = repo / "GOALS.md"
    goals.write_text("read more\n", encoding="utf-8")
    lock = repo / ".git" / "index.lock"
    lock.write_text("", encoding="utf-8")                # what a merge in progress leaves
    with caplog.at_level("WARNING"):
        assert blocks._commit(goals, "brain update via tool", "A") is False
    assert "FAILED" in caplog.text and "GOALS.md" in caplog.text
    lock.unlink()
    assert "GOALS.md" in _git(repo, "status", "--porcelain")          # changed, not recorded


def test_a_lock_that_goes_away_between_tries_does_not_lose_the_commit(repo, monkeypatch):
    goals = repo / "GOALS.md"
    goals.write_text("read more\n", encoding="utf-8")
    lock = repo / ".git" / "index.lock"
    lock.write_text("", encoding="utf-8")
    monkeypatch.setattr(blocks.time, "sleep", lambda s: lock.unlink(missing_ok=True))
    assert blocks._commit(goals, "brain update via tool", "A") is True
    assert "GOALS.md" in _git(repo, "log", "--name-only", "-1")


def test_a_file_that_was_moved_away_is_recorded_as_gone_or_as_nothing(repo):
    tracked = repo / "old-skill.md"
    tracked.write_text("a skill\n", encoding="utf-8")
    _git(repo, "add", "old-skill.md")
    _git(repo, "commit", "-q", "-m", "a tracked draft")
    tracked.unlink()
    assert blocks._commit(tracked, "skill draft moved to active", "B") is True
    assert "old-skill.md" not in _git(repo, "ls-files")
    never = repo / "never-tracked.md"                     # an untracked draft that moved
    assert blocks._commit(never, "skill draft moved to active", "B") is True


def test_a_skill_does_not_stay_on_when_git_refuses_to_record_it(repo, tmp_path, monkeypatch):
    drafts, active = repo / "drafts", repo / "active"
    drafts.mkdir()
    active.mkdir()
    monkeypatch.setattr(paths, "SKILL_DRAFTS_DIR", drafts)
    monkeypatch.setattr(paths, "SKILLS_ACTIVE_DIR", active)
    conn = db_mod.connect(tmp_path / "s.sqlite")
    try:
        text = ("# check-first\n\nUse before answering a factual question: look it up first.\n\n"
                "1. Search.\n2. Read the first result.\n3. Answer from what you read.\n")
        (drafts / "check-first.md").write_text(text, encoding="utf-8")
        skills.record_draft(conn, "check-first", text, [])
        spec = skills.enrich(conn, {"name": "check-first"})[1]
        (repo / ".git" / "index.lock").write_text("", encoding="utf-8")
        with pytest.raises(RuntimeError, match="could not record"):
            skills.switch_on(conn, spec)
        assert (drafts / "check-first.md").is_file() and not (active / "check-first.md").exists()
        row = conn.execute("SELECT status FROM skills WHERE name='check-first'").fetchone()
        assert row["status"] == "draft"
        (repo / ".git" / "index.lock").unlink()
        assert "on trial" in skills.switch_on(conn, spec)             # and then it works
        assert (active / "check-first.md").is_file()
        assert "active/check-first.md" in _git(repo, "ls-files")
    finally:
        conn.close()
