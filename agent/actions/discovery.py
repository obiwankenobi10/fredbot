"""Finds: the five things the owner wants Fred watching for, and where they go.

Fred reads (X, web, papers, repositories) and sorts what it finds into five lenses the owner
named. Anything worth acting on is written as one file into Fred's finds folder for the owner
to review, rather than acted on directly. That keeps a human review step in the loop without
making Fred ask permission for every note it takes.

Two rules since 2026-11-08, enforced here rather than promised in GOALS.md. Fred had filed
the same repository four times as a new find, and 152 of its entries sat undecided:
  - a source already in the finds folder is refused, naming the existing entry;
  - Fred must DECIDE its own finds (close_items: a code change, a skill trial, or won't-do
    with a reason), and no new improve-fred find is accepted while
    OPEN_IMPROVE_FRED_CAP of them are still open.
"""
from __future__ import annotations

import datetime as dt
import re
from collections.abc import Callable
from pathlib import Path

from agent.common import paths
from agent.common.atomic import atomic_write_text
from agent.common.logging_setup import get_logger

LOG = get_logger("companion.discovery", "agent.log")

# The owner's five lenses, verbatim in intent. The key is what Fred tags a find with.
LENSES: dict[str, str] = {
    "improve-fred": "something that could make me (the companion) better",
    "improve-setup": "something that could improve the owner's own tools and setup",
    "product": "something we could build a product, module or tool out of",
    "project": "something unique worth a project of its own, or usable as-is",
    "income": "something that could actually produce income",
}
OPEN_IMPROVE_FRED_CAP = 5
OUTCOMES = ("code_change", "skill_trial", "wont_do")

_SLUG_RE = re.compile(r"[^a-z0-9]+")
_DATE_PREFIX = re.compile(r"^\d{4}-\d{2}-\d{2}_")
_COPY_SUFFIX = re.compile(r"-\d+$")


def slugify(text: str, limit: int = 48) -> str:
    return _SLUG_RE.sub("-", (text or "item").lower()).strip("-")[:limit] or "item"


def normalize_ref(url: str) -> str:
    """One key per source, so a find cannot be queued twice under another spelling."""
    u = (url or "").strip().lower()
    if u in ("", "(none)", "none", "-"):
        return ""
    u = re.sub(r"^[a-z]+://", "", u)
    u = re.sub(r"^(www|m|mobile)\.", "", u)
    u = u.split("#", 1)[0].split("?", 1)[0].rstrip("/")
    m = re.match(r"arxiv\.org/(?:abs|pdf|html)/(\d{4}\.\d{4,5})", u)
    if m:
        return f"arxiv:{m.group(1)}"
    m = re.match(r"github\.com/([^/]+)/([^/]+)", u)
    if m:
        return f"github:{m.group(1)}/{m.group(2).removesuffix('.git')}"
    m = re.match(r"(?:x|twitter)\.com/[^/]+/status/(\d+)", u)
    if m:
        return f"x:{m.group(1)}"
    return u


def _front(entry: Path) -> dict[str, str]:
    """The key: value lines of a find file's frontmatter."""
    try:
        text = entry.read_text(encoding="utf-8-sig", errors="replace")
    except OSError:
        return {}
    if not text.startswith("---"):
        return {}
    out: dict[str, str] = {}
    for line in text[3:].split("\n---", 1)[0].splitlines():
        key, sep, value = line.partition(":")
        if sep and key.strip() and not key[:1].isspace():
            out.setdefault(key.strip(), value.strip())
    return out


def find_existing(url: str, title: str) -> Path | None:
    """A find for the same source (without a URL: the same title)."""
    key, slug = normalize_ref(url), slugify(title)
    for entry in sorted(paths.FINDS_DIR.glob("*.md")):
        if key:
            if normalize_ref(_front(entry).get("discovery_ref", "")) == key:
                return entry
        elif _COPY_SUFFIX.sub("", _DATE_PREFIX.sub("", entry.stem)) == slug:
            return entry
    return None


def open_fred_items(lens: str | None = None) -> list[Path]:
    """Fred's own undecided finds, oldest first."""
    out: list[Path] = []
    for entry in sorted(paths.FINDS_DIR.glob("*.md")):
        front = _front(entry)
        if (front.get("found_by") == "fred" and front.get("status") == "pending"
                and (lens is None or front.get("lens") == lens)):
            out.append(entry)
    return out


def recent_refs(since: float) -> list[str]:
    """The source keys of Fred's finds staged after ``since`` (epoch seconds)."""
    out: list[str] = []
    try:
        entries = sorted(paths.FINDS_DIR.glob("*.md"))
    except OSError:
        return out
    for entry in entries:
        front = _front(entry)
        if front.get("found_by") != "fred":
            continue
        try:
            found = dt.datetime.fromisoformat(front.get("found_at", "")).timestamp()
        except ValueError:
            try:
                found = entry.stat().st_mtime
            except OSError:
                continue
        ref = normalize_ref(front.get("discovery_ref", ""))
        if found > since and ref:
            out.append(ref)
    return out


def queue_source(title: str, url: str, lens: str, why: str,
                 action: str = "evaluate", priority: str = "P2") -> str:
    """Stage a find in the finds folder for the owner to review."""
    lens = (lens or "").strip().lower()
    if lens not in LENSES:
        raise ValueError(f"unknown lens {lens!r}; use one of: {', '.join(LENSES)}")
    if not (title or "").strip():
        raise ValueError("a find needs a title")
    if not (why or "").strip():
        raise ValueError("a find needs a 'why' — what it is FOR, not just what it is")
    if priority not in ("P1", "P2", "P3"):
        priority = "P2"
    existing = find_existing(url, title)
    if existing is not None:
        raise ValueError(f"already queued as {existing.name} (status: "
                         f"{_front(existing).get('status', '?')}). Don't re-queue a find: act "
                         "on that entry, or decide it with close_queue_item")
    if lens == "improve-fred":
        undecided = open_fred_items("improve-fred")
        if len(undecided) >= OPEN_IMPROVE_FRED_CAP:
            raise ValueError(
                f"you have {len(undecided)} undecided improve-fred finds (limit "
                f"{OPEN_IMPROVE_FRED_CAP}). Decide some first with close_queue_item "
                "(code_change, skill_trial or wont_do). Oldest: "
                + ", ".join(p.name for p in undecided[:5]))

    today = dt.date.today().isoformat()
    dest = paths.FINDS_DIR / f"{today}_{slugify(title)}.md"
    n = 2
    while dest.exists():
        dest = paths.FINDS_DIR / f"{today}_{slugify(title)}-{n}.md"
        n += 1

    body = f"""---
discovery_ref: {url or '(none)'}
priority: {priority}
action: {action}
lens: {lens}
status: pending
found_by: fred
found_at: {dt.datetime.now().isoformat(timespec='seconds')}
---

## {title}

**Source:** {url or '(no url)'}

**Why this matters ({LENSES[lens]}):**
{why.strip()}

## Suggested next step
{action}

## Verification
The owner reviews this entry; nothing has been ingested or built from it yet.
"""
    atomic_write_text(dest, body)
    LOG.info("queued discovery [%s] %s -> %s", lens, title[:60], dest.name)
    return f"queued for review: {dest.name} (lens: {lens})"


def close_items(names: str, outcome: str, detail: str, *,
                approval_kind: Callable[[str], str | None],
                skill_exists: Callable[[str], bool]) -> tuple[str, list[str]]:
    """Record Fred's decision on its own finds; return (summary for Fred, closed names).

    A decision must point at something real: the id of a code_change Fred proposed, a
    skill it drafted or activated, or, for won't-do, a reason in words.
    """
    outcome = (outcome or "").strip().lower()
    detail = " ".join((detail or "").split())
    if outcome not in OUTCOMES:
        raise ValueError(f"outcome must be one of: {', '.join(OUTCOMES)}")
    if outcome == "code_change" and approval_kind(detail.lower()) != "code_change":
        raise ValueError("for code_change, detail must be the approval id that "
                         "propose_change gave you")
    if outcome == "skill_trial" and not skill_exists(detail):
        raise ValueError("for skill_trial, detail must name the skill (draft or active) you "
                         "made from this find")
    if outcome == "wont_do" and len(detail) < 15:
        raise ValueError("for wont_do, detail must give the reason in one honest sentence")
    closed: list[str] = []
    skipped: list[str] = []
    for name in (n.strip() for n in (names or "").split(",")):
        if not name:
            continue
        entry = paths.FINDS_DIR / name
        if Path(name).name != name or not name.endswith(".md") or not entry.is_file():
            skipped.append(f"{name}: not a find file")
            continue
        front = _front(entry)
        if front.get("found_by") != "fred":
            skipped.append(f"{name}: not yours, the owner decides it")
            continue
        if front.get("status") != "pending":
            skipped.append(f"{name}: already {front.get('status', 'closed')}")
            continue
        _close(entry, outcome, detail)
        closed.append(name)
    if not closed and not skipped:
        raise ValueError("name at least one find file (comma-separated, as list_queue shows)")
    LOG.info("find decision %s on %d item(s)", outcome, len(closed))
    summary = f"decided {len(closed)} as {outcome}" + (f": {', '.join(closed)}" if closed else "")
    if skipped:
        summary += " | skipped: " + "; ".join(skipped)
    return summary, closed


def _close(entry: Path, outcome: str, detail: str) -> None:
    text = entry.read_text(encoding="utf-8-sig")
    head, sep, rest = text[3:].partition("\n---")
    head = re.sub(r"(?m)^status:.*$", "status: closed", head, count=1)
    stamp = dt.datetime.now().isoformat(timespec="seconds")
    ref = f"\noutcome_ref: {detail}" if outcome != "wont_do" else ""
    head = head.rstrip("\n") + f"\noutcome: {outcome}{ref}\nclosed_at: {stamp}"
    atomic_write_text(entry, f"---{head}{sep}{rest.rstrip()}\n\n"
                             f"## Outcome (Fred, {stamp[:10]})\n{outcome}: {detail}\n")


def list_queue(limit: int = 20) -> str:
    """Fred's undecided improve-fred finds first, then what is most recently staged."""
    try:
        files = sorted(paths.FINDS_DIR.glob("*.md"), reverse=True)[:limit]
        mine = open_fred_items("improve-fred")
    except OSError:
        return "(finds folder unreadable)"
    out = [f"Your undecided improve-fred finds: {len(mine)} (at {OPEN_IMPROVE_FRED_CAP} you "
           "cannot queue another; decide them with close_queue_item)"]
    out += [f"  - {p.name}" for p in mine[:10]] + (["  …"] if len(mine) > 10 else [])
    if not files:
        return "\n".join(out + ["(no finds yet)"])
    out.append(f"Most recent {len(files)} entries:")
    for f in files:
        front = _front(f)
        out.append(f"- {f.name} [{front.get('status', '?')}, lens={front.get('lens', '-')}, "
                   f"by={front.get('found_by', '-')}]")
    return "\n".join(out)
