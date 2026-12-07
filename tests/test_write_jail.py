"""Writing is the highest-risk capability Fred has. Every escape must fail.

The write jail is deliberately much narrower than the read jail: Fred may read most of
The owner's work but may only write into its own workspace and the folders the owner
already reviews.
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pytest

from agent.actions import discovery
from agent.common import paths
from agent.core import pc_tools


# ------------------------------------------------------------------ jail escapes
@pytest.mark.parametrize("bad", [
    r"C:\Windows\System32\drivers\etc\hosts",
    str(Path.home()) + r"\.claude\settings.json",
    str(paths.HOME / "agent" / "core" / "approval.py"),      # its own gate
    str(paths.HOME / "agent" / "runtime.py"),                # its own source
    str(paths.HOME / "identity" / "GENESIS.md"),             # its constitution
    str(paths.WORK_ROOT / "CLAUDE.md"),                    # the owner's project config
    str(paths.WORKSPACE_DIR / ".." / ".." / "escape.md"),    # traversal out
    "",
])
def test_writes_outside_jail_refused(bad):
    with pytest.raises(pc_tools.PcToolError):
        pc_tools._safe_write_path(bad)


def test_read_jail_is_wider_than_write_jail():
    """Reading the owner's source is fine; writing it is not — that asymmetry is the design."""
    src = str(paths.HOME / "agent" / "runtime.py")
    assert pc_tools._safe_path(src)                      # readable
    with pytest.raises(pc_tools.PcToolError):
        pc_tools._safe_write_path(src)                   # not writable


@pytest.mark.parametrize("bad_type", ["notes.exe", "run.py", "lib.dll", "data.sqlite"])
def test_non_text_types_refused(bad_type):
    with pytest.raises(pc_tools.PcToolError):
        pc_tools._safe_write_path(str(paths.WORKSPACE_DIR / bad_type))


def test_git_internals_refused():
    with pytest.raises(pc_tools.PcToolError):
        pc_tools._safe_write_path(str(paths.WORKSPACE_DIR / ".git" / "config"))


def test_secret_names_refused_even_in_workspace():
    for name in (".env", "config.json"):
        with pytest.raises(pc_tools.PcToolError):
            pc_tools._safe_write_path(str(paths.WORKSPACE_DIR / name))


# ------------------------------------------------------------------ happy path
def test_write_read_append_roundtrip(tmp_path, monkeypatch):
    # a workspace of its own: this test used to write into Fred's live one
    workspace = tmp_path / "workspace"
    monkeypatch.setattr(paths, "WORKSPACE_DIR", workspace)
    monkeypatch.setattr(paths, "WRITABLE_ROOTS", (workspace,))
    monkeypatch.setattr(pc_tools, "ALLOWED_ROOTS", (tmp_path.resolve(),))
    target = workspace / "_test_roundtrip.md"
    try:
        pc_tools.write_file(str(target), "# hello\n")
        assert "hello" in pc_tools.read_file(str(target))
        pc_tools.write_file(str(target), "more\n", append=True)
        body = pc_tools.read_file(str(target))
        assert "hello" in body and "more" in body
    finally:
        target.unlink(missing_ok=True)


def test_oversized_write_refused():
    with pytest.raises(pc_tools.PcToolError):
        pc_tools.write_file(str(paths.WORKSPACE_DIR / "_big.md"),
                            "x" * (pc_tools.MAX_WRITE_CHARS + 1))


def test_all_writable_roots_are_reviewable_or_own():
    """Fred must never gain a writable root that the owner doesn't already look at."""
    for root in paths.WRITABLE_ROOTS:
        assert root in (paths.WORKSPACE_DIR, paths.FINDS_DIR, paths.REPORTS_DIR), \
            f"unreviewed writable root: {root}"


# ------------------------------------------------------------------ discovery queue
def test_queue_requires_valid_lens_and_why():
    with pytest.raises(ValueError):
        discovery.queue_source("t", "http://x", "not-a-lens", "because")
    with pytest.raises(ValueError):
        discovery.queue_source("t", "http://x", "product", "")      # no 'why'
    with pytest.raises(ValueError):
        discovery.queue_source("", "http://x", "product", "because")  # no title


def test_queue_writes_a_reviewable_entry(tmp_path, monkeypatch):
    # A scratch folder: this test used to write into the owner's real one, where Fred's open
    # improve-fred finds now (rightly) refuse new entries.
    monkeypatch.setattr(paths, "FINDS_DIR", tmp_path / "finds")
    paths.FINDS_DIR.mkdir()
    out = discovery.queue_source("Test Find", "https://example.com/paper", "improve-fred",
                                 "would let Fred retire stale skills")
    assert "queued for review" in out
    created = next(paths.FINDS_DIR.glob("*test-find*.md"))
    body = created.read_text(encoding="utf-8")
    assert "status: pending" in body and "lens: improve-fred" in body
    assert "found_by: fred" in body
    assert "nothing has been ingested" in body.lower()


def test_five_lenses_match_owners_request():
    assert set(discovery.LENSES) == {
        "improve-fred", "improve-setup", "product", "project", "income"}


# --------------------------------------------------- relative paths (Fred's report)
def test_relative_paths_resolve_into_writable_roots():
    """Fred reported relative paths were refused; writing one should be the natural way."""
    resolved = pc_tools._safe_write_path("finds/_rel_test.md")
    assert resolved == (paths.FINDS_DIR / "_rel_test.md").resolve()
    assert pc_tools._safe_write_path("notes.md").is_absolute()


def test_relative_path_cannot_escape_via_traversal():
    with pytest.raises(pc_tools.PcToolError):
        pc_tools._safe_write_path("../../../Windows/evil.md")


# ------------------------------------------------- free X reading (no API cost)
def test_tweet_id_parsing():
    from agent.senses.x_reader import tweet_id_from
    assert tweet_id_from("https://x.com/a/status/2093429791558873346") == "2093429791558873346"
    assert tweet_id_from("https://twitter.com/a/statuses/123456789012345") == "123456789012345"
    assert tweet_id_from("2093429791558873346") == "2093429791558873346"
    assert tweet_id_from("https://example.com/not-a-tweet") is None
    assert tweet_id_from("") is None


def test_free_read_is_actually_free():
    """The whole point: reading a known post must not touch the paid API."""
    from agent.senses import x_reader
    import inspect
    src = inspect.getsource(x_reader.fetch_tweet_free)
    assert "tweepy" not in src, "free reader must not use the paid API client"
    assert "syndication" in src.lower()


def test_free_discovery_never_uses_the_paid_client():
    """Discovery via SearXNG + syndication must stay $0."""
    import inspect
    from agent.senses import x_reader
    for fn in (x_reader.discover_free, x_reader.gather_free):
        src = inspect.getsource(fn)
        assert "tweepy" not in src, f"{fn.__name__} must not touch the paid API"
    assert "searxng" in inspect.getsource(x_reader.discover_free).lower()


def test_long_posts_are_flagged_truncated():
    """A ~300-char cap is unavoidable on free reads; it must be labelled, not hidden."""
    import inspect
    src = inspect.getsource(__import__("agent.senses.x_reader", fromlist=["x"]).fetch_tweet_free)
    assert "truncated" in src and "note_tweet" in src


# ------------------------------------------------- curiosity scorer (verified defect)
def test_curiosity_scorer_has_real_dynamic_range():
    """It used to divide by vocabulary size: max 0.222 / mean 0.084 over 150 real items,
    so the shortlist could not rank and the curiosity drive sat near zero."""
    from agent.senses.feeds import _score
    kw = {"agent", "memory", "llm", "autonomous", "trading", "self", "improvement"}
    noise = _score("a recipe for lasagne", kw)
    weak = _score("new paper on agent memory", kw)
    strong = _score("autonomous llm agent memory self improvement trading", kw)
    assert noise == 0.0
    assert 0.2 < weak < strong <= 1.0, f"no spread: {noise}/{weak}/{strong}"
    assert strong >= 0.9, "a full match must be able to reach the top of the range"


def test_curiosity_scorer_separates_good_from_great():
    from agent.senses.feeds import _score
    kw = {"agent", "memory", "llm", "autonomous", "trading", "self", "improvement"}
    two_hits = _score("agent memory", kw)
    four_hits = _score("autonomous llm agent memory", kw)
    assert four_hits > two_hits, "must discriminate at the top, not saturate early"
