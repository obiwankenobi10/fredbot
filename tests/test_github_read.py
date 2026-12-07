"""github_read: authenticated, read-only, capped GitHub reading.

2026-11-10: Fred ran out of GitHub mid-dig because he read api.github.com through a web
fetch (anonymous: 60 calls an hour for the whole machine). A fake GitHub (httpx
MockTransport) and a fake token only: no network, and the real token is never touched.
"""
from __future__ import annotations

import asyncio
import base64
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import httpx
import pytest

from agent.actions import github_read as gh

QUOTA = {"x-ratelimit-remaining": "4990", "x-ratelimit-limit": "5000", "x-ratelimit-reset": "0"}
FAKE = "fake-token-for-tests"


def files(text: str) -> dict:
    return {"type": "file", "content": base64.b64encode(text.encode()).decode(), "encoding": "base64"}


ROUTES = {
    "/repos/o/r": {"full_name": "o/r", "description": "an agent that grows", "stargazers_count": 262000,
                   "forks_count": 58000, "license": {"spdx_id": "MIT"}, "default_branch": "main",
                   "pushed_at": "2026-11-09T10:00:00Z", "topics": ["agents"]},
    "/repos/o/r/contents": [{"type": "file", "name": "README.md", "size": 10},
                            {"type": "dir", "name": "agent"}],
    "/repos/o/r/contents/agent": [{"type": "file", "name": "curator.py", "size": 4200}],
    "/repos/o/r/contents/agent/curator.py": files("\n".join(f"line {i}" for i in range(1, 3001))),
    "/repos/o/r/contents/logo.png": {"type": "file", "content": base64.b64encode(b"\x89PNG\x00\x00").decode()},
    "/search/code": {"total_count": 1, "items": [{"path": "agent/curator.py", "text_matches": [
        {"fragment": "def archive_stale(skill):\n    ..."}]}]},
}


@pytest.fixture()
def seen(monkeypatch):
    requests: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        if request.url.path == "/repos/o/r/readme":
            return httpx.Response(200, text="# Hermes\n" + "x" * 9000, headers=QUOTA)
        body = ROUTES.get(request.url.path)
        if request.url.path.startswith("/repos/o/limited"):
            return httpx.Response(403, json={"message": "rate limit"},
                                  headers={**QUOTA, "x-ratelimit-remaining": "0"})
        return httpx.Response(200, json=body, headers=QUOTA) if body is not None else \
            httpx.Response(404, json={"message": "Not Found"})
    monkeypatch.setattr(gh, "TRANSPORT", httpx.MockTransport(handler))
    monkeypatch.setattr(gh, "_token", lambda: FAKE)
    return requests


def read(**args) -> str:
    return asyncio.run(gh.read(args))


def test_a_repo_summary_is_authenticated_and_never_shows_the_token(seen):
    out = read(repo="https://github.com/o/r")
    assert "an agent that grows" in out and "MIT" in out and "dir   agent" in out
    assert "first 6,000 of" in out and "4990/5000 left" in out
    assert all(r.headers["Authorization"] == f"Bearer {FAKE}" for r in seen)
    assert all(r.method == "GET" for r in seen), "read-only by construction"
    assert FAKE not in out and out.startswith(gh.HEADER)


def test_folders_and_files_with_paging(seen):
    assert "curator.py  (4,200 bytes)" in read(repo="o/r", path="agent")
    first = read(repo="o/r", path="agent/curator.py")
    assert "line 1\n" in first and "call again with from_line=" in first
    next_from = int(first.split("from_line=")[1].split()[0])
    later = read(repo="o/r", path="agent/curator.py", from_line=next_from)
    assert f"line {next_from}\n" in later
    assert len(first) < gh.MAX_CHARS + 600, "a page stays within the cap"


def test_a_blob_link_carries_its_ref_and_path(seen):
    read(repo="https://github.com/o/r/blob/v2/agent/curator.py")
    assert seen[-1].url.path == "/repos/o/r/contents/agent/curator.py"
    assert seen[-1].url.params["ref"] == "v2"


def test_binary_files_are_not_dumped(seen):
    assert "binary file" in read(repo="o/r", path="logo.png")


def test_code_search_stays_inside_the_repo(seen):
    out = read(repo="o/r", search="archive stale")
    assert "agent/curator.py" in out and "def archive_stale" in out
    assert seen[-1].url.params["q"] == "archive stale repo:o/r"


@pytest.mark.parametrize("repo,path", [("not a repo", ""), ("o/r", "../../etc"),
                                       ("o/r; rm", "")])
def test_odd_input_is_refused_before_any_request(seen, repo, path):
    assert read(repo=repo, path=path).startswith("refused:") and not seen


def test_missing_and_rate_limited_are_plain_answers(seen):
    assert "not found on GitHub" in read(repo="o/r", path="nope.py")
    assert "rate limit reached" in read(repo="o/limited")


def test_web_fetches_of_the_api_are_turned_back_and_others_pass():
    hook = gh.make_api_redirect()
    deny = asyncio.run(hook({"tool_input": {"url": "https://api.github.com/repos/o/r"}}, None, None))
    out = deny["hookSpecificOutput"]
    assert out["permissionDecision"] == "deny" and "github_read" in out["permissionDecisionReason"]
    for url in ("https://github.com/o/r", "https://raw.githubusercontent.com/o/r/main/x.py"):
        assert asyncio.run(hook({"tool_input": {"url": url}}, None, None)) == {}


def test_every_web_reading_waking_has_the_tool():
    from agent.core.attention import FREE_TOOLS
    from agent.selfmod.critique import CRITIQUE_TOOLS
    from agent.senses.research import RESEARCH_TOOL_ALLOWLIST
    name = "mcp__companion__github_read"
    assert name in FREE_TOOLS and name in CRITIQUE_TOOLS and name in RESEARCH_TOOL_ALLOWLIST
    from agent.core.chat import CHAT_ALLOWLIST
    assert name in CHAT_ALLOWLIST
    brain = (ROOT / "agent" / "core" / "brain.py").read_text(encoding="utf-8")
    assert '"PreToolUse": [HookMatcher(hooks=[make_api_redirect()])]' in brain
