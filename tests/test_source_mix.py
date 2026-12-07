"""Repositories are a source of their own, and the kinds of source take turns.

Design decision, 2026-11-22: "Fred is not researching GitHub repositories enough compared to papers."
Measured that day: 989 feed items, none from GitHub; 137 papers saved against 17
repositories. No network here: GitHub is a fake.
"""
from __future__ import annotations

import asyncio
import datetime as dt
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import httpx
import pytest

from agent.actions import github_read as gh
from agent.common import paths
from agent.common.config import CompanionConfig
from agent.memory import db as db_mod
from agent.memory.episodic import Journal
from agent.senses import feeds
from agent.senses.ideation import build_shortlist, source_mix_text


@pytest.fixture()
def journal(tmp_path):
    conn = db_mod.connect(tmp_path / "t.sqlite")
    yield Journal(conn)
    conn.close()


def repo(name: str, stars: int, **extra) -> dict:
    return {"full_name": name, "description": "An autonomous agent with agent memory",
            "html_url": f"https://github.com/{name}", "stargazers_count": stars,
            "language": "Python", "pushed_at": "2026-11-20T10:00:00Z",
            "topics": ["llm", "agents"], **extra}


def test_github_fills_the_feed_with_new_repos_active_repos_and_releases(journal, monkeypatch):
    asked = []

    def fake_get(self, path, params=None):
        asked.append((path, (params or {}).get("q", "")))
        if path == "/search/repositories":
            return {"items": [repo("acme/agent-kit", 2400), repo("old/fork", 9, fork=True),
                              repo("dead/project", 5000, archived=True)]}
        if path == "/repos/NousResearch/hermes-agent/releases/latest":
            return {"tag_name": "v0.9.0", "published_at": "2026-11-19T00:00:00Z",
                    "html_url": "https://github.com/NousResearch/hermes-agent/releases/v0.9.0",
                    "body": "Skill curator now archives stale skills."}
        raise OSError("404")                      # a watched repo without releases

    monkeypatch.setattr(feeds.FeedGatherer, "_github_get", fake_get)
    gatherer = feeds.FeedGatherer(CompanionConfig(), journal)
    items = gatherer._fetch_github()
    by_id = {i.ext_id: i for i in items}
    assert "acme/agent-kit#2026-11" in by_id, "the month of the last push is part of the id"
    assert not any("fork" in k or "dead" in k for k in by_id), "forks and archives are skipped"
    kit = by_id["acme/agent-kit#2026-11"]
    assert kit.source == "github" and "2,400 stars" in kit.summary and kit.score > 0.1
    release = by_id["NousResearch/hermes-agent@v0.9.0"]
    assert "Skill curator" in release.summary and release.score >= 0.6
    searches = [q for path, q in asked if path == "/search/repositories"]
    assert len(searches) == 2 and "created:>" in searches[0] and "pushed:>" in searches[1]
    assert len(items) == 3, "the same repository can match both searches"
    assert gatherer._store(items) == 2 and gatherer._store(items) == 0, "stored once"


def test_a_github_outage_costs_only_the_github_part(journal, monkeypatch):
    def down(self, path, params=None):
        raise OSError("rate limited")

    monkeypatch.setattr(feeds.FeedGatherer, "_github_get", down)
    assert feeds.FeedGatherer(CompanionConfig(), journal)._fetch_github() == []


def add(journal: Journal, source: str, n: int, score: float) -> None:
    with journal.conn:
        for i in range(n):
            journal.conn.execute(
                "INSERT INTO feed_items(ts, source, ext_id, title, summary, url, author, score, "
                "status) VALUES (?,?,?,?,?,?,?,?, 'new')",
                (time.time(), source, f"{source}{i}", f"{source} item {i}", "s", "u", "a",
                 score - i * 0.01))


def test_the_shortlist_takes_turns_between_kinds_of_source(journal):
    add(journal, "arxiv", 20, 0.95)      # papers outscore everything, as they do live
    add(journal, "github", 4, 0.40)
    add(journal, "x", 4, 0.30)
    text, ids = build_shortlist(journal, limit=9)
    kinds = [line.split("]")[0].lstrip("- [") for line in text.splitlines()]
    assert kinds.count("github") == 3 and kinds.count("x") == 3 and kinds.count("arxiv") == 3
    assert kinds[:3] == ["arxiv", "github", "x"], "the best of each kind first"
    add(journal, "web", 1, 0.2)
    assert len(build_shortlist(journal, limit=30)[1]) == 29, "nothing is lost when one kind runs out"


def save(folder: Path, url: str, n: int) -> None:
    stamp = dt.datetime.now().isoformat(timespec="seconds")
    for i in range(n):
        (folder / f"{len(list(folder.iterdir())):04d}.md").write_text(
            f"---\ndiscovery_ref: {url}{i}\nstatus: pending\nfound_by: fred\n"
            f"found_at: {stamp}\n---\n", encoding="utf-8")


def test_fred_is_told_his_own_mix_and_which_kind_is_behind(tmp_path, monkeypatch):
    monkeypatch.setattr(paths, "FINDS_DIR", tmp_path)
    save(tmp_path, "https://arxiv.org/abs/2611.1000", 12)
    save(tmp_path, "https://github.com/acme/kit", 2)
    text = source_mix_text()
    assert "12 papers, 2 repositories" in text and "behind on repositories" in text
    save(tmp_path, "https://github.com/more/kit", 5)
    assert "in balance" in source_mix_text()
    save(tmp_path, "https://github.com/lots/kit", 30)
    assert "behind on papers" in source_mix_text()


def test_the_mix_reaches_the_wakings_that_choose_sources():
    attention = (ROOT / "agent" / "core" / "attention.py").read_text(encoding="utf-8")
    research = (ROOT / "agent" / "senses" / "research.py").read_text(encoding="utf-8")
    assert "{shortlist}{source_mix}" in attention
    assert "source_mix=source_mix_text()" in attention
    assert "RESEARCH_PROMPT + source_mix_text()" in research


def test_fred_can_search_github_for_repositories(monkeypatch):
    seen = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        return httpx.Response(200, json={"total_count": 1, "items": [repo("acme/agent-kit", 2400)]},
                              headers={"x-ratelimit-remaining": "29"})

    monkeypatch.setattr(gh, "TRANSPORT", httpx.MockTransport(handler))
    monkeypatch.setattr(gh, "_token", lambda: "test-token-not-real")
    out = asyncio.run(gh.read({"find": "agent memory stars:>500"}))
    assert "acme/agent-kit · 2,400 stars" in out and out.startswith(gh.HEADER)
    assert seen[0].url.path == "/search/repositories"
    assert seen[0].url.params["q"] == "agent memory stars:>500"
    assert "test-token-not-real" not in out
    assert asyncio.run(gh.read({})).startswith("refused:"), "no repo and no find: still refused"
