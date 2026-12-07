"""Free X discovery: sources, scoring, and the gathering loop.

Context (2026-09-29): the background gatherer stored ZERO X posts in ~107 runs, and two
independent stages were broken, each hiding the other:
  1. Discovery: SearXNG's engines were CAPTCHA'd / access-denied / rate-limited from this
     IP, and the one that answered (yandex) does not index X. `site:x.com` found nothing.
  2. Scoring: substring keywords that did not include the very topics Fred searched for.
     Karpathy's "vibe coding" post and a post about open models in Codex both scored 0.0,
     and the gatherer drops anything at 0 — so fixing search alone would still store nothing.
Discovery now starts from Hacker News, where people share X posts, and scoring works on
whole words. These tests pin both, without touching the network.
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pytest

from agent.memory import db as db_mod
from agent.memory.episodic import Journal
from agent.senses import x_reader as xr


# ================================================================== scoring
@pytest.mark.parametrize("text", [
    "There's a new kind of coding I call vibe coding, because the LLMs are getting too good",
    "Enterprise teams can now use open models like GLM-5.3 Flash and Kimi K3 natively in Codex",
    "Apple accidentally left Claude.md files in today's Apple Support app update",
])
def test_posts_that_scored_zero_before_now_pass(text):
    """Each of these was measured at 0.0 (or near it) and would have been dropped."""
    score, _ = xr.score_post(text)
    assert score > 0, f"relevant post dropped: {text!r}"


@pytest.mark.parametrize("text, lens", [
    ("Our new storage array is cheaper on average", "improve-setup"),    # was 'rag'
    ("I carry an umbrella", "income"),                                   # was 'arr'
    ("a personal note", "improve-fred"),                                 # was 'persona'
    ("the rapid decline", "product"),                                    # was 'api'
    ("read it in the newspaper", "project"),                             # was 'paper'
])
def test_substrings_no_longer_trigger_lenses(text, lens):
    """The first scorer matched bare substrings; these all fired a lens."""
    _, lenses = xr.score_post(text, topic="t")         # topic keeps it scorable
    assert lens not in lenses, f"{text!r} still triggers {lens}"


def test_retrieval_is_its_own_word_not_an_eval():
    _, lenses = xr.score_post("better retrieval for agents")
    assert "improve-setup" in lenses                    # via 'retrieval', legitimately


def test_off_topic_posts_are_dropped():
    assert xr.score_post("Just posted my vacation photos from the beach") == (0.0, [])


def test_noise_is_dropped_even_when_on_topic():
    assert xr.score_post("Huge LLM giveaway! follow me and retweet to win")[0] == 0.0


def test_the_hn_comment_can_carry_the_relevance():
    """A terse post linked from an AI discussion is on-topic because of where it was shared."""
    bare = xr.score_post("wow, look at this")
    shared = xr.score_post("wow, look at this",
                           context="shared on Hacker News in thread: LLM agents | fine-tuning")
    assert bare[0] == 0.0 and shared[0] > 0.0


def test_a_topic_search_is_evidence_of_relevance():
    assert xr.score_post("something short", topic="agent memory")[0] > 0.0


def test_configured_interests_count():
    assert xr.score_post("new ideas in reinforcement learning")[0] > 0.0
    assert xr.score_post("a note about widgets", interests=["widgets"])[0] > 0.0


def test_the_paid_path_single_argument_call_still_works():
    score, lenses = xr.score_post("an LLM paper on arxiv")
    assert score > 0 and "project" in lenses


# ============================================================ Hacker News source
class _Resp:
    def __init__(self, payload: dict) -> None:
        self._b = json.dumps(payload).encode()

    def read(self) -> bytes:
        return self._b

    def __enter__(self) -> "_Resp":
        return self

    def __exit__(self, *a) -> None:
        return None


def _hn(hits: list[dict]):
    """A fake urlopen serving one page of Algolia hits for x.com and none for twitter.com."""
    calls: list[str] = []

    def fake(req, timeout=0):
        url = req.full_url if hasattr(req, "full_url") else str(req)
        calls.append(url)
        return _Resp({"hits": hits if "query=x.com" in url else []})
    return fake, calls


def test_hn_extracts_posts_from_html_escaped_comments(monkeypatch):
    """Algolia returns comment_text HTML-escaped; the post URL is only visible unescaped."""
    hits = [{"created_at_i": 1_900_000_100, "story_title": "LLM agents in production",
             "comment_text": "see <a href=\"https:&#x2F;&#x2F;x.com&#x2F;karpathy&#x2F;status&#x2F;"
                             "1886192184808149383\">this</a> about agents"},
            {"created_at_i": 1_900_000_200, "story_title": "Old site",
             "comment_text": "https:&#x2F;&#x2F;twitter.com&#x2F;someone&#x2F;status&#x2F;"
                             "2049986504617820551"}]
    fake, _ = _hn(hits)
    monkeypatch.setattr("urllib.request.urlopen", fake)
    posts, newest = xr.discover_hn(1_900_000_000)
    urls = [u for u, _ in posts]
    assert "https://x.com/karpathy/status/1886192184808149383" in urls
    assert "https://x.com/someone/status/2049986504617820551" in urls, "twitter.com is normalised"
    assert newest == 1_900_000_200
    ctx = dict(posts)["https://x.com/karpathy/status/1886192184808149383"]
    assert "LLM agents in production" in ctx and "<a" not in ctx, "context is clean text"


def test_hn_deduplicates_a_post_shared_twice(monkeypatch):
    link = "https:&#x2F;&#x2F;x.com&#x2F;a&#x2F;status&#x2F;1111111111111111111"
    fake, _ = _hn([{"created_at_i": 1, "comment_text": link},
                   {"created_at_i": 2, "comment_text": link}])
    monkeypatch.setattr("urllib.request.urlopen", fake)
    posts, _ = xr.discover_hn(0)
    assert len(posts) == 1


def test_hn_only_asks_for_items_newer_than_the_cursor(monkeypatch):
    fake, calls = _hn([])
    monkeypatch.setattr("urllib.request.urlopen", fake)
    xr.discover_hn(1_234_567_890)
    assert calls and all("created_at_i%3E1234567890" in c for c in calls)


def test_hn_being_down_never_raises(monkeypatch):
    def boom(*a, **k):
        raise OSError("network down")
    monkeypatch.setattr("urllib.request.urlopen", boom)
    posts, newest = xr.discover_hn(42)
    assert posts == [] and newest == 42, "the cursor must not move past unread items"


# ================================================================ SearXNG source
def test_blocked_engines_are_reported_by_name(monkeypatch):
    payload = {"results": [{"url": "https://arxiv.org/abs/1"}],
               "unresponsive_engines": [["brave", "too many requests"], ["mojeek", "access denied"]]}
    monkeypatch.setattr("urllib.request.urlopen", lambda *a, **k: _Resp(payload))
    urls, reason = xr._searx_x_posts("AI agents", 8)
    assert urls == [] and reason.startswith("engines blocked")
    assert "brave" in reason and "mojeek" in reason


def test_discover_free_does_not_sleep_into_a_suspension(monkeypatch):
    """SearXNG will not re-query a suspended engine, so retrying only sleeps (8s, 16s...)."""
    payload = {"results": [], "unresponsive_engines": [["brave", "too many requests"]]}
    monkeypatch.setattr("urllib.request.urlopen", lambda *a, **k: _Resp(payload))
    slept: list[float] = []
    monkeypatch.setattr(time, "sleep", slept.append)
    assert xr.discover_free("LLM", retries=3) == []
    assert slept == []


# ================================================================ the gathering loop
@pytest.fixture()
def journal(tmp_path):
    conn = db_mod.connect(tmp_path / "x.sqlite")
    yield Journal(conn)
    conn.close()


def _posts(**texts: str):
    def fetch(url_or_id):
        tid = xr.tweet_id_from(url_or_id)
        text = texts.get(tid)
        return None if text is None else {"id": tid, "text": text, "author": "a",
                                          "url": f"https://x.com/i/status/{tid}", "truncated": False}
    return fetch


def test_gather_stores_relevant_posts_and_drops_the_rest(journal, monkeypatch):
    rel, off = "1000000000000000001", "1000000000000000002"
    monkeypatch.setattr(xr, "discover_hn", lambda since: ([
        (f"https://x.com/a/status/{rel}", "shared on Hacker News in thread: LLMs"),
        (f"https://x.com/b/status/{off}", "shared on Hacker News in thread: gardening"),
    ], 1_900_000_000))
    searx_calls: list[str] = []

    def blocked(topic, limit):
        searx_calls.append(topic)
        return [], "engines blocked: brave (too many requests)"
    monkeypatch.setattr(xr, "_searx_x_posts", blocked)
    monkeypatch.setattr(xr, "fetch_tweet_free",
                        _posts(**{rel: "Our coding agents now run on open models",
                                  off: "My tomatoes are finally ripe"}))
    monkeypatch.setattr(time, "sleep", lambda s: None)

    kept = xr.gather_free(journal, ["AI agents", "LLM", "agent memory", "RL"])

    assert kept == 1
    rows = journal.conn.execute("SELECT ext_id, summary, status FROM feed_items").fetchall()
    assert [r["ext_id"] for r in rows] == [rel]
    assert rows[0]["status"] == "new"
    assert "Hacker News" in rows[0]["summary"], "the HN context travels with the post"
    assert searx_calls == ["AI agents"], "stop at the first sign the engines are blocked"
    assert xr._kv(journal, xr.HN_CURSOR_KEY) == "1900000000", "cursor advances"
    assert xr._kv(journal, xr.LAST_STORED_KEY) is not None


def test_gather_is_idempotent_across_runs(journal, monkeypatch):
    tid = "1000000000000000003"
    monkeypatch.setattr(xr, "discover_hn",
                        lambda since: ([(f"https://x.com/a/status/{tid}", "LLM thread")], 5))
    monkeypatch.setattr(xr, "_searx_x_posts", lambda t, n: ([], "no X posts in the results"))
    reads: list[str] = []

    def fetch(u):
        reads.append(u)
        return _posts(**{tid: "LLM agents"})(u)
    monkeypatch.setattr(xr, "fetch_tweet_free", fetch)
    monkeypatch.setattr(time, "sleep", lambda s: None)

    assert xr.gather_free(journal, ["LLM"]) == 1
    assert xr.gather_free(journal, ["LLM"]) == 0
    assert len(reads) == 1, "a stored post is never read again"


def test_reads_per_run_are_capped(journal, monkeypatch):
    many = [(f"https://x.com/a/status/{2000000000000000000 + i}", "LLM") for i in range(60)]
    monkeypatch.setattr(xr, "discover_hn", lambda since: (many, 9))
    monkeypatch.setattr(xr, "_searx_x_posts", lambda t, n: ([], "no X posts in the results"))
    reads: list[str] = []
    monkeypatch.setattr(xr, "fetch_tweet_free", lambda u: reads.append(u) or None)
    monkeypatch.setattr(time, "sleep", lambda s: None)
    xr.gather_free(journal, ["LLM"], max_reads=40)
    assert len(reads) == 40


def test_an_empty_run_records_why(journal, monkeypatch):
    """The old gatherer logged 'nothing' at INFO ~107 times and nobody noticed."""
    monkeypatch.setattr(xr, "discover_hn", lambda since: ([], since))
    monkeypatch.setattr(xr, "_searx_x_posts",
                        lambda t, n: ([], "engines blocked: duckduckgo (CAPTCHA)"))
    monkeypatch.setattr(time, "sleep", lambda s: None)
    assert xr.gather_free(journal, ["LLM"]) == 0
    reason = xr._kv(journal, xr.LAST_REASON_KEY)
    assert "HN found 0" in reason and "CAPTCHA" in reason


# ============================================================ Fred's search_x tool
def test_search_x_uses_hn_first_and_skips_searxng_when_it_has_enough(monkeypatch):
    hn = [f"https://x.com/a/status/{3000000000000000000 + i}" for i in range(12)]
    monkeypatch.setattr(xr, "discover_hn_topic", lambda topic, limit: hn[:limit])
    called: list[str] = []
    monkeypatch.setattr(xr, "_searx_x_posts", lambda t, n: called.append(t) or ([], ""))
    assert xr.discover_free("LLM", limit=8) == hn[:8]
    assert called == [], "no need to touch the blocked engines"


def test_search_x_tops_up_from_searxng_without_duplicates(monkeypatch):
    shared = "https://x.com/a/status/4000000000000000001"
    monkeypatch.setattr(xr, "discover_hn_topic", lambda topic, limit: [shared])
    monkeypatch.setattr(xr, "_searx_x_posts",
                        lambda t, n: ([shared, "https://x.com/b/status/4000000000000000002"], ""))
    out = xr.discover_free("LLM", limit=8)
    assert out == [shared, "https://x.com/b/status/4000000000000000002"]


def test_hn_topic_search_reads_escaped_comment_links(monkeypatch):
    hits = [{"comment_text": "see https:&#x2F;&#x2F;x.com&#x2F;karpathy&#x2F;status&#x2F;"
                             "1886192184808149383 on LLMs"}]
    monkeypatch.setattr("urllib.request.urlopen", lambda *a, **k: _Resp({"hits": hits}))
    assert xr.discover_hn_topic("LLM") == ["https://x.com/karpathy/status/1886192184808149383"]
