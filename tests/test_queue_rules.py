"""The finds rules that replaced a promise in GOALS.md (2026-11-08).

Context: Fred filed github.com/tigerless-labs/agent-memory as a new find four times
(10-03, 10-13, 10-25, 11-06), and 152 of its queue entries sat undecided. A rule Fred
writes into its own GOALS.md is a promise; these rules live in the tool.
"""
from __future__ import annotations

import re
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pytest

from agent.actions import discovery
from agent.common import paths
from agent.core import pc_tools


@pytest.fixture()
def finds(tmp_path, monkeypatch):
    folder = tmp_path / "finds"
    folder.mkdir()
    monkeypatch.setattr(paths, "FINDS_DIR", folder)
    return folder


def entry(queue: Path, name: str, *, ref: str = "(none)", lens: str = "improve-fred",
          status: str = "pending", by: str = "fred") -> Path:
    path = queue / name
    path.write_text(f"---\ndiscovery_ref: {ref}\nlens: {lens}\nstatus: {status}\n"
                    f"found_by: {by}\n---\n\n## {name}\n", encoding="utf-8")
    return path


def lookups(kind: str | None = None, skills: tuple[str, ...] = ()) -> dict:
    return {"approval_kind": lambda _id: kind, "skill_exists": lambda name: name in skills}


# ------------------------------------------------------------------ duplicates
def test_one_key_per_source():
    n = discovery.normalize_ref
    assert (n("https://github.com/tigerless-labs/agent-memory")
            == n("http://www.github.com/tigerless-labs/agent-memory/blob/main/README.md")
            == "github:tigerless-labs/agent-memory")
    assert n("https://arxiv.org/abs/2609.04198v2") == n("arxiv.org/pdf/2609.04198") \
        == "arxiv:2609.04198"
    assert n("https://twitter.com/a/status/123?s=20") == n("https://x.com/b/status/123") \
        == "x:123"
    assert n("https://example.com/post/") == n("example.com/post#top")
    assert n("(none)") == "" and n("") == ""


def test_the_fifth_tigerless_entry_is_refused(finds):
    entry(finds, "2026-10-03_agent-memory.md",
          ref="https://github.com/tigerless-labs/agent-memory")
    with pytest.raises(ValueError, match="already queued as 2026-10-03_agent-memory.md"):
        discovery.queue_source("agent-memory, measured this time",
                               "https://github.com/tigerless-labs/agent-memory/tree/main",
                               "improve-setup", "the same repository again")


def test_another_spelling_of_the_same_paper_counts_too(finds):
    found = finds / "2026-09-01_paper.md"
    found.write_text("---\ndiscovery_ref: https://arxiv.org/abs/2609.11596\n---\n",
                     encoding="utf-8")
    with pytest.raises(ValueError, match="already queued"):
        discovery.queue_source("EBL core", "https://arxiv.org/pdf/2609.11596v3", "project",
                               "worth a project")


def test_without_a_url_the_title_decides(finds):
    assert "queued" in discovery.queue_source("A note with no link", "", "project", "it matters")
    with pytest.raises(ValueError, match="already queued"):
        discovery.queue_source("A note with no link", "", "project", "again")


# ------------------------------------------------------------------ decide or drop
def test_open_improve_fred_finds_cap_new_ones(finds):
    for i in range(discovery.OPEN_IMPROVE_FRED_CAP):
        entry(finds, f"2026-11-0{i}_find-{i}.md")
    entry(finds, "2026-11-07_owners.md", by="owner")        # the owner's own never count
    with pytest.raises(ValueError, match="undecided improve-fred"):
        discovery.queue_source("Another self-improvement", "https://example.com/new",
                               "improve-fred", "would help me")
    assert "queued" in discovery.queue_source("A product idea", "https://example.com/p",
                                              "product", "the owner decides these, no cap")


def test_a_decision_must_point_at_something_real(finds):
    entry(finds, "a.md")
    with pytest.raises(ValueError, match="outcome"):
        discovery.close_items("a.md", "maybe", "x", **lookups())
    with pytest.raises(ValueError, match="approval id"):
        discovery.close_items("a.md", "code_change", "deadbeef", **lookups(kind=None))
    with pytest.raises(ValueError, match="approval id"):
        discovery.close_items("a.md", "code_change", "deadbeef", **lookups(kind="send_x_post"))
    with pytest.raises(ValueError, match="skill"):
        discovery.close_items("a.md", "skill_trial", "ghost-skill", **lookups())
    with pytest.raises(ValueError, match="reason"):
        discovery.close_items("a.md", "wont_do", "meh", **lookups())


def test_closing_rewrites_the_entry_and_frees_the_cap(finds):
    for i in range(discovery.OPEN_IMPROVE_FRED_CAP):
        entry(finds, f"f{i}.md")
    summary, closed = discovery.close_items("f0.md, f1.md", "wont_do",
                                            "duplicate of f2.md, nothing new in it", **lookups())
    assert closed == ["f0.md", "f1.md"] and "decided 2" in summary
    body = (finds / "f0.md").read_text(encoding="utf-8")
    assert "status: closed" in body and "outcome: wont_do" in body and "## Outcome" in body
    assert body.count("---") == 2, "frontmatter stays one block"
    assert len(discovery.open_fred_items("improve-fred")) == 3
    assert "queued" in discovery.queue_source("Now there is room", "https://example.com/r",
                                              "improve-fred", "fits under the cap again")


def test_a_code_change_outcome_keeps_its_id(finds):
    entry(finds, "a.md")
    discovery.close_items("a.md", "code_change", "1a2b3c4d", **lookups(kind="code_change"))
    front = discovery._front(finds / "a.md")
    assert front["status"] == "closed" and front["outcome_ref"] == "1a2b3c4d"


def test_fred_cannot_close_what_is_not_his(finds):
    entry(finds, "owners.md", by="owner")
    entry(finds, "done.md", status="processed")
    summary, closed = discovery.close_items("owners.md, done.md, ../x.md, nope.md", "wont_do",
                                            "not relevant to my work any more", **lookups())
    assert closed == []
    assert "not yours" in summary and "already processed" in summary
    assert "not a find file" in summary


def test_list_queue_puts_the_debt_first(finds):
    entry(finds, "2026-11-01_x.md")
    out = discovery.list_queue()
    assert out.startswith("Your undecided improve-fred finds: 1")
    assert "2026-11-01_x.md" in out


# ------------------------------------------------------------------ /status line
def test_status_separates_shipping_from_note_keeping(tmp_path):
    from agent.memory import db as db_mod
    from agent.selfmod import dev_score
    conn = db_mod.connect(tmp_path / "s.sqlite")
    now = time.time()
    conn.execute("INSERT INTO events(ts, kind, content, provenance, tags) VALUES (?,?,?,?,?)",
                 (now, "action", "Code change merged: x — merged abc", "user-said",
                  "code-change,merged"))
    conn.execute("INSERT INTO events(ts, kind, content, provenance, tags) VALUES (?,?,?,?,?)",
                 (now, "action", "queued for review: y.md", "self-inferred", "discovery,queue"))
    conn.commit()
    lines = dev_score.summary(conn).splitlines()
    assert "1 code changes merged" in lines[0] and "queue 0 decided / 1 filed" in lines[0]
    assert lines[1].startswith("note-keeping 7d:")
    conn.close()


# ------------------------------------------------------------------ reading long files
def test_read_file_pages_through_a_long_file(tmp_path, monkeypatch):
    """Fred cannot change code it cannot read; runtime.py is past one page."""
    monkeypatch.setattr(pc_tools, "ALLOWED_ROOTS", (tmp_path.resolve(),))
    big = tmp_path / "paging.txt"
    big.write_text("".join(f"line {i:05d} {'x' * 40}\n" for i in range(1500)) + "THE_END\n",
                   encoding="utf-8")
    try:
        pages, start = [], 1
        for _ in range(10):
            page = pc_tools.read_file(str(big), start)
            pages.append(page.split("… [truncated")[0])
            m = re.search(r"start_line=(\d+)", page)
            if not m:
                break
            start = int(m.group(1))
        text = "".join(pages)
        assert len(pages) > 1 and "THE_END" in text
        assert all(text.count(f"line {i:05d} ") == 1 for i in range(1500)), \
            "no line lost or repeated at a page edge"
    finally:
        big.unlink(missing_ok=True)
