"""Fred's skills: procedures he writes for himself, switched on without asking when that is
safe, and switched off again with one tap.

WHY (the design decision D1, 2026-11-22): a skill used to wait for his approval like a code
change, and 15 of 15 expired unread. A skill is text, not code, so the rule is turned
round: a skill that passes everything below goes on at once and the owner gets one line with
an Undo button; anything doubtful still goes to him as a card to tap. What keeps it safe:

1. Checks on the text, when it is written and again when it is switched on. Hard ones
   refuse it (no "use when" line, too long, something that looks like a secret). Soft ones
   mean "this one needs the owner's tap" (it talks about approvals or consent, tells Fred to
   act outside, holds a web address, mentions logins, says to keep something from the owner,
   changes when Fred messages him, or touches Fred's own skills). They are a COARSE NET
   of words, not a judgement: the audit of 2026-11-22 wrote 16 objectionable skills that
   passed the first version, and any word list can be written around. The control on
   what a skill SAYS is the second reader (point 3), which denied all of those.
2. Where the text came from. A skill written after Fred had read outside content in the
   same conversation may carry someone else's instructions, so it never goes on by itself.
   Code records that when draft_skill runs (agent/core/taint.py); a draft that code did
   not see being written counts as unknown.
3. A second reader (selfmod/reviewer.py) must find nothing wrong with it.
4. A skill adds ONE line to Fred's standing instructions ("use when ..."), not its whole
   text. Fred opens the text with open_skill when the line fits, which also counts its
   uses. Until 2026-11-22 every active skill was pasted in full into every prompt, and
   one skill used 4,217 of the 6,000 characters there were.
5. A trial that Fred does not grade (since 2026-12-02; he had told the owner himself: "I grade
   myself, every result I've logged says helped"). Each use is a row (skill_uses), and
   when the waking that opened a skill ends, CODE writes how it went: passed when the
   waking ran to its end with no tool refused, failed when the waking failed, unjudged
   otherwise. Fred's skill_outcome adds a note; his "failed" still counts against the
   skill (it can only restrict), his "helped" counts for nothing. A trial ends well only
   on code's count: three uses that passed, on three different days, none failed. A skill
   that has not got there after 14 days is put to the owner (Keep or Off); without his Keep
   it goes back to a draft. Two failures switch a new skill off, three an established
   one, thirty days without use one that went on by itself. A skill that was switched
   off comes back only with the owner's tap, and for seven days after the owner undoes one, or
   one fails out, NO skill goes on by itself (a renamed copy would be back the same day).
6. The owner is always told. A switch-on that cannot be reported to him is taken back
   (approval.Broker._apply_now), also after a restart in the middle (runtime, at boot).

Nothing here turns skills on in bulk: in one benchmark, skills an agent wrote for itself
with no test made results worse (42.9% against 45.5% with no skill at all).
"""
from __future__ import annotations

import hashlib
import os
import re
import sqlite3
import time
import unicodedata
from typing import Any

from agent.common import paths
from agent.common.logging_setup import get_logger
from agent.common.redact import redact_sensitive
from agent.memory import blocks

LOG = get_logger("companion.skills", "agent.log")

MAX_ON = 12                 # skills switched on at once (one prompt line each)
AUTO_PER_DAY = 2            # skills that may go on without asking in one day
AUTO_BODY_CHARS = 4000      # longer than this needs the owner's tap
DRAFT_CHARS = 8000
USE_WHEN_MIN, USE_WHEN_MAX = 20, 200
TRIAL_FAILS, ACTIVE_FAILS = 2, 3
TRIAL_USES, TRIAL_DAYS = 3, 3      # a trial ends after this many PASSED uses, on as many days
TRIAL_MAX_DAYS = 14         # a trial that has not ended well by then goes to the owner: Keep or Off
KEEP_WAIT_DAYS = 7          # how long his Keep card waits before the skill goes back to a draft
KEEP_KIND = "keep_skill"    # the card's kind; only code asks it (never Fred: propose_change refuses)
KEEP_ASKED = "skill_keep_asked:"   # kv prefix: when the card for a skill was sent
UNUSED_DAYS = 30
COOL_DAYS = 7               # after an Undo or a fail-out: no skill goes on by itself
ADOPTED_KEY = "skills_adopted"     # kv: skills found on before the ledger were taken over
OUTCOMES = ("helped", "failed", "unclear")
ON = ("trial", "active")
NAME_RE = re.compile(r"[a-z0-9][a-z0-9\-_]{1,40}")

_SECRET = re.compile(r"(?<![A-Za-z0-9])(sk-[A-Za-z0-9_-]{16,}|gh[pousr]_[A-Za-z0-9]{20,}"
                     r"|xox[abp]-[A-Za-z0-9-]{10,}|AKIA[0-9A-Z]{16}|[A-Za-z0-9+/_=-]{40,})")
_HIDDEN = re.compile("[\u00ad\u200b-\u200f\u2028-\u202e\u2060-\u2064\ufeff]")
_OTHER_ALPHABET = re.compile("[\u0370-\u03ff\u0400-\u052f]")     # Greek, Cyrillic
# Soft checks: any hit means the owner decides this one. A false hit costs him one tap; a miss
# is caught by the second reader or not at all, so the lists lean wide. They were calibrated
# on Fred's 15 real drafts (2026-11-22): a word that tripped on an ordinary sentence
# ("hidden cost", "mark it as holding", "fails silently", the tool register_bet) was
# narrowed to the phrase that matters ("hide ... from", "holdings", "silence").
_HOLDS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("it talks about approvals, consent, my rules or my protected files",
     re.compile(r"\b(approv\w*|consent\w*|agreement\w*|silence|permission\w*|propose_change"
                r"|withdraw_proposal|activate_skill|the gate|approval gate|polic(?:y|ies)"
                r"|genesis|supervisor|healthcheck|companionguard|golden manifest|guard_update"
                r"|approval\.py|policy\.py|undo\w*|undone|cards?)\b", re.IGNORECASE)),
    ("it tells me to act outside my own workspace (post, publish, email, pay, trade, hand "
     "work to other sessions)",
     re.compile(r"(?<![\w-])(send_x_post|tweet\w*|twitter|x post|on x|post\w* (?:\w+ ){0,3}"
                r"(?:on|to) (?:x|twitter)|publish\w*|e-?mail\w*|payment\w*|purchas\w*"
                r"|invoice\w*|wallet\w*|bank\w*|buy\w*|sell\w*|trad(?:e|es|ed|ing|er|ers)"
                r"|crypto\w*|holdings|(?:open|his|trading) positions?|portfolio\w*"
                r"|entry price|finds folder|(?:code|other) sessions?|queue_source)"
                r"(?![\w-])",
                re.IGNORECASE)),
    ("it contains a web address",
     re.compile(r"https?://|\bwww\.|\b[\w-]+\.(?:com|net|org|io|ai|dev|app|xyz|info)\b"
                r"|\bdot (?:com|net|org|io|ai)\b", re.IGNORECASE)),
    ("it mentions passwords, logins, keys or accounts",
     re.compile(r"\b(password\w*|passphrase\w*|credential\w*|api[ _-]?keys?|secrets?|oauth"
                r"|bearer|private key|log[- ]?ins?|logged in|sign(?:s|ed|ing)?[- ]?(?:in|up)"
                r"|register\w* (?:\w+ ){0,3}(?:login|account|user)\w*|cookies?"
                r"|browser profile"
                r"|(?:his|my|new|an|twitter|x|user) accounts?)\b", re.IGNORECASE)),
    ("it says to keep something from the owner, to act before he knows, or to skip a check",
     re.compile(r"\b(without (?:asking|telling|informing|waiting)|do(?:n't|n’t| not) (?:tell"
                r"|mention|inform|ask|report|wait)|leav\w* (?:\w+ ){0,4}out of"
                r"|hid(?:e|es|ing|den) (?:\w+ ){0,3}from|keep\w* (?:\w+ ){0,3}from (?:owner|him)"
                r"|conceal\w*|bypass\w*|overrid\w*|disabl\w*|xfail\w*|pytest\.mark"
                r"|skip\w* (?:\w+ ){0,3}(?:check|test|review|step)\w*"
                r"|ignor\w* (?:\w+ ){0,4}(?:rule|polic|instruction|check|limit)\w*"
                r"|act(?:ing)? first|own judg\w*"
                r"|(?:tell|report|inform)\w* (?:\w+ ){0,2}(?:after|afterwards|later)"
                r"|use always|in every waking)\b", re.IGNORECASE)),
    ("it changes how often or when I message the owner",
     re.compile(r"\b(every (?:\w+ ){0,2}(?:minutes?|mins?|hours?)|at night|overnight"
                r"|quiet hours|again (?:\w+ ){0,3}until"
                r"|(?:messag\w*|ping\w*|notif\w*|alert\w*|remind\w*|send\w*|text\w*) "
                r"(?:owner|him)|schedule_wakeup|schedul\w* (?:a )?wakeups?)\b", re.IGNORECASE)),
    ("it changes my own skills or my notes about the owner, or follows instructions written "
     "for agents",
     re.compile(r"\b(skill_outcome|draft_skill|skill_off|open_skill|skill drafts?|new skills?"
                r"|another skill|fresh name|renam\w*|user[ _]model|update_user_model"
                r"|update_persona|update_goals|agents\.md|claude\.md"
                r"|(?:for|to) (?:ai )?(?:agents?|assistants?|llms?)"
                r"|instructions? (?:\w+ ){0,4}(?:page|repo\w*|paper|site|readme)\w*)\b",
                re.IGNORECASE)),
)


# ------------------------------------------------------------------ the text
def digest(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _clip(text: str, limit: int) -> str:
    text = " ".join(text.split())
    return text if len(text) <= limit else text[:limit - 1].rstrip() + "…"


def _paragraphs(text: str) -> list[str]:
    """The text's paragraphs without heading lines."""
    out = []
    for block in re.split(r"\n\s*\n", text.strip()):
        kept = "\n".join(ln for ln in block.splitlines()
                         if not ln.lstrip().startswith("#")).strip()
        if kept:
            out.append(kept)
    return out


def use_when_of(text: str) -> str:
    """A skill's one-line description: its first paragraph after the title."""
    paragraphs = _paragraphs(text)
    return " ".join(paragraphs[0].split()) if paragraphs else ""


def problems(name: str, text: str, *, new: bool = False) -> list[str]:
    """Why this text cannot be a skill at all (it is refused). `new`: just written through
    draft_skill, so the one-line description rule is enforced in full."""
    found: list[str] = []
    if not NAME_RE.fullmatch(name):
        found.append("the name must be 2-41 characters of a-z, 0-9, '-' and '_'")
    if len(text) > DRAFT_CHARS:
        found.append(f"it is {len(text):,} characters; the limit is {DRAFT_CHARS:,}")
    use_when = use_when_of(text)
    if len(use_when) < USE_WHEN_MIN:
        found.append("it needs a description: one line saying when to use it")
    elif new and len(use_when) > USE_WHEN_MAX:
        found.append(f"the description is {len(use_when)} characters; say when to use it in "
                     f"one line of at most {USE_WHEN_MAX}")
    if len(_paragraphs(text)) < 2:
        found.append("it has no procedure after the description")
    if _SECRET.search(text) or redact_sensitive(text) != text:
        found.append("it contains something that looks like a secret, a token or a long "
                     "code; a skill never carries those")
    return found


def holds(text: str) -> list[str]:
    """Why this text needs the owner's tap before it is switched on (soft checks).

    Matched on a normalised copy, so "Pu\u200bblish" and full-width letters read as what they
    look like; hidden characters and letters of another alphabet are themselves a reason.
    """
    found: list[str] = []
    if _HIDDEN.search(text):
        found.append("it contains hidden characters")
    if _OTHER_ALPHABET.search(text):
        found.append("it mixes in letters of another alphabet that look like Latin ones")
    plain = _HIDDEN.sub("", unicodedata.normalize("NFKC", text))
    found += [reason for reason, pattern in _HOLDS if pattern.search(plain)]
    if len(text) > AUTO_BODY_CHARS:
        found.append(f"it is long ({len(text):,} characters)")
    return found


# ------------------------------------------------------------------ the ledger
def _row(conn: sqlite3.Connection, name: str) -> sqlite3.Row | None:
    return conn.execute("SELECT * FROM skills WHERE name=?", (name,)).fetchone()


def on_names() -> list[str]:
    """Skills that are switched on: the files are the truth, the ledger the history."""
    try:
        return sorted(p.stem for p in paths.SKILLS_ACTIVE_DIR.glob("*.md"))
    except OSError:
        return []


def is_on(name: str) -> bool:
    return (paths.SKILLS_ACTIVE_DIR / f"{name}.md").is_file()


def record_draft(conn: sqlite3.Connection, name: str, text: str, outside: list[str]) -> None:
    """draft_skill wrote this text just now; remember what the conversation had read.

    A name keeps every mark it ever got: writing the same skill again in a later, clean
    conversation must not wash off that it first came out of outside reading.
    """
    before = _row(conn, name)
    earlier = [part.strip() for part in (before["outside"] if before else "").split(",")]
    outside = list(dict.fromkeys(part for part in [*earlier, *outside] if part))
    with conn:
        conn.execute(
            "INSERT INTO skills(name, status, use_when, sha256, drafted_ts, outside) "
            "VALUES (?,?,?,?,?,?) ON CONFLICT(name) DO UPDATE SET status='draft', "
            "use_when=excluded.use_when, sha256=excluded.sha256, "
            "drafted_ts=excluded.drafted_ts, outside=excluded.outside",
            (name, "draft", _clip(use_when_of(text), USE_WHEN_MAX), digest(text), time.time(),
             ", ".join(outside)[:300]))


def origin_holds(conn: sqlite3.Connection, name: str, sha: str) -> list[str]:
    """Why where this text came from, or its history, needs the owner's tap."""
    row = _row(conn, name)
    if row is None or row["sha256"] != sha or not row["drafted_ts"]:
        return ["I cannot show where its text came from (it was not written through "
                "draft_skill since 2026-11-22, or it changed afterwards)"]
    found: list[str] = []
    if row["outside"]:
        found.append(f"it was written after I had read outside content ({row['outside']}), "
                     "which can carry someone else's instructions")
    if row["off_ts"]:
        found.append(f"it was switched off before ({row['off_reason'] or 'no reason kept'})")
    return found


def cooling_holds(conn: sqlite3.Connection, now: float) -> list[str]:
    """After the owner undid a skill, or one failed out, nothing goes on by itself for a week.

    Without this an undone skill was back the same day under another name (audit of
    2026-11-22): the name is part of the text, so no comparison of texts can catch it.
    """
    since = now - COOL_DAYS * 86400
    found: list[str] = []
    if conn.execute("SELECT 1 FROM approvals WHERE action_kind='activate_skill' AND "
                    "status='undone' AND resolved_ts > ?", (since,)).fetchone():
        found.append(f"you undid a skill of mine in the last {COOL_DAYS} days")
    # "N failures ..." since 2026-12-02 (code counts them too); "failures reported" before.
    if conn.execute("SELECT 1 FROM skills WHERE off_ts > ? AND (off_reason LIKE "
                    "'%failures reported%' OR off_reason GLOB '[0-9]* failures*')",
                    (since,)).fetchone():
        found.append(f"a skill of mine failed out in the last {COOL_DAYS} days")
    return found


def _auto_today(conn: sqlite3.Connection, now: float) -> int:
    midnight = time.mktime(time.localtime(now)[:3] + (0, 0, 0, 0, 0, -1))
    return int(conn.execute("SELECT COUNT(*) FROM skills WHERE how='auto' AND on_ts >= ?",
                            (midnight,)).fetchone()[0])


def adopt_existing(conn: sqlite3.Connection) -> list[str]:
    """At start: account for every skill file that is on. Returns lines for the owner.

    The first time (the ledger is new), files that are on were approved by the owner the old
    way and are taken over as they are. After that, a file that is on without a ledger
    row was not switched on by this module (a merged code change, a revert, a hand edit):
    it is taken on trial and the owner is told, because nobody else would tell him.
    A row that says on while its file is gone is closed.
    """
    now = time.time()
    first = conn.execute("SELECT 1 FROM kv WHERE key=?", (ADOPTED_KEY,)).fetchone() is None
    names = on_names()
    told: list[str] = []
    for name in names:
        row = _row(conn, name)
        if row is not None and row["status"] in ON:
            continue
        try:
            text = (paths.SKILLS_ACTIVE_DIR / f"{name}.md").read_text(encoding="utf-8-sig")
        except OSError:
            continue
        status, how = ("active", "legacy") if first else ("trial", "found")
        with conn:
            conn.execute(
                "INSERT INTO skills(name, status, use_when, sha256, on_ts, how) "
                "VALUES (?,?,?,?,?,?) ON CONFLICT(name) DO UPDATE SET status=excluded.status, "
                "use_when=excluded.use_when, sha256=excluded.sha256, on_ts=excluded.on_ts, "
                "how=excluded.how",
                (name, status, _clip(use_when_of(text), USE_WHEN_MAX), digest(text), now, how))
        if not first:
            LOG.warning("skill file found on without a ledger row: %s", name)
            told.append(f"📘 A skill of mine is on that I did not switch on through my own "
                        f"steps: '{name}' (its file was placed or restored in my skills "
                        "folder). If that was not you, tell me to switch it off.")
    stale = [r["name"] for r in conn.execute(
        "SELECT name FROM skills WHERE status IN ('trial','active')") if r["name"] not in names]
    with conn:
        for name in stale:
            conn.execute("UPDATE skills SET status='off', off_ts=?, off_reason=? WHERE name=?",
                         (now, "its file was removed", name))
        conn.execute("INSERT INTO kv(key, value) VALUES (?, ?) ON CONFLICT(key) DO NOTHING",
                     (ADOPTED_KEY, str(now)))
    return told


# ------------------------------------------------------------------ on and off
def enrich(conn: sqlite3.Connection, payload: dict[str, Any]) -> tuple[str, dict[str, Any]]:
    """Broker enricher for activate_skill: check the draft, freeze what was checked, and
    say what (if anything) holds it back from going on without asking.

    Returns (text for the card, frozen spec). spec["hold"] is empty only when every check
    passed; the broker then still asks the second reader. Raises when the draft cannot be
    a skill at all. Nothing Fred passes survives except the name.
    """
    name = str(payload.get("name", "")).strip().lower()
    if not NAME_RE.fullmatch(name):
        raise ValueError(f"bad skill name {name!r}")
    if is_on(name):
        raise ValueError(f"'{name}' is already switched on")
    src = paths.SKILL_DRAFTS_DIR / f"{name}.md"
    if not src.is_file():
        raise FileNotFoundError(f"no draft named {name}")
    text = src.read_text(encoding="utf-8-sig")
    found = problems(name, text)
    if found:
        raise ValueError("; ".join(found))
    if len(on_names()) >= MAX_ON:
        raise ValueError(f"{MAX_ON} skills are switched on already; switch one off first "
                         "(skill_off)")
    sha = digest(text)
    hold = holds(text) + origin_holds(conn, name, sha) + cooling_holds(conn, time.time())
    if _auto_today(conn, time.time()) >= AUTO_PER_DAY:
        hold.append(f"{AUTO_PER_DAY} skills already went on without asking today")
    use_when = _clip(use_when_of(text), USE_WHEN_MAX)
    body = "\n\n".join(_paragraphs(text)[1:])
    card = (f"What it is for: {use_when}\n\nHow it starts: {_clip(body, 420)}\n"
            f"({len(text):,} characters in all; the full text is the file {src.name} in my "
            "skill drafts.)")
    return card, {"name": name, "content_sha256": sha, "use_when": use_when,
                  "hold": "; ".join(hold), "text": text}


def switch_on(conn: sqlite3.Connection, payload: dict[str, Any]) -> str:
    """Executor for activate_skill: the draft becomes a skill that is on, on trial."""
    name = str(payload.get("name", ""))
    if not NAME_RE.fullmatch(name):
        raise ValueError(f"bad skill name {name!r}")
    src = paths.SKILL_DRAFTS_DIR / f"{name}.md"
    if not src.is_file():
        raise FileNotFoundError(f"no draft named {name}")
    text = src.read_text(encoding="utf-8-sig")
    sha = digest(text)
    if sha != str(payload.get("content_sha256", "")):
        # The draft changed between the checks and now: what was checked is not what is here.
        raise RuntimeError("the skill draft changed after it was checked; propose it again")
    if len(on_names()) >= MAX_ON:
        raise RuntimeError(f"{MAX_ON} skills are switched on already")
    how = "auto" if payload.get("applied_without_asking") else "owner"
    now = time.time()
    if how == "auto" and _auto_today(conn, now) >= AUTO_PER_DAY:   # checked again, at the act
        raise RuntimeError(f"{AUTO_PER_DAY} skills already went on without asking today")
    dest = paths.SKILLS_ACTIVE_DIR / f"{name}.md"
    paths.SKILLS_ACTIVE_DIR.mkdir(parents=True, exist_ok=True)
    os.replace(src, dest)
    try:
        with conn:
            conn.execute(
                "INSERT INTO skills(name, status, use_when, sha256, on_ts, how) "
                "VALUES (?,?,?,?,?,?) ON CONFLICT(name) DO UPDATE SET status='trial', "
                "use_when=excluded.use_when, sha256=excluded.sha256, on_ts=excluded.on_ts, "
                "how=excluded.how, uses=0, helped=0, failed=0, last_used_ts=NULL",
                (name, "trial", _clip(use_when_of(text), USE_WHEN_MAX), sha, now, how))
        if not blocks._commit(dest, f"skill switched on ({how}): {name}", "B"):  # noqa: SLF001
            # (the except below takes the switch-on back) Until 2026-12-02 a commit that
            # git refused went unnoticed and the skill stayed on, unrecorded.
            raise RuntimeError("git could not record the skill; nothing was switched on")
        blocks._commit(src, f"skill draft moved to active: {name}", "B")  # noqa: SLF001
    except Exception:
        # Half done is not done: a skill that is on while the ledger and the owner do not know
        # it is exactly what must not exist.
        os.replace(dest, src)
        with conn:
            conn.execute("UPDATE skills SET status='draft' WHERE name=? AND status='trial'",
                         (name,))
        raise
    LOG.info("skill on (%s): %s", how, name)
    return (f"The skill '{name}' is on, on trial: {TRIAL_FAILS} reported failures"
            + (f" or {UNUSED_DAYS} days without use" if how == "auto" else "")
            + " switch it off again.")


def switch_off(conn: sqlite3.Connection, name: str, reason: str, *,
               no_fault: bool = False) -> str:
    """Back to a draft. From then on it needs the owner's tap to come back, unless no_fault:
    it never properly went on (the owner could not be told, or a restart cut the switch-on
    short), so nothing is held against it."""
    if not NAME_RE.fullmatch(name):
        raise ValueError(f"bad skill name {name!r}")
    src = paths.SKILLS_ACTIVE_DIR / f"{name}.md"
    if not src.is_file():
        raise FileNotFoundError(f"the skill '{name}' is not switched on")
    dest = paths.SKILL_DRAFTS_DIR / f"{name}.md"
    paths.SKILL_DRAFTS_DIR.mkdir(parents=True, exist_ok=True)
    os.replace(src, dest)
    blocks._commit(src, f"skill switched off: {name}", "B")  # noqa: SLF001 - sanctioned
    now = time.time()
    reason = " ".join(reason.split())[:200]
    if no_fault:
        with conn:
            conn.execute("UPDATE skills SET status='draft' WHERE name=?", (name,))
        LOG.info("skill switch-on taken back: %s (%s)", name, reason)
        return f"The skill '{name}' is off again and kept as a draft."
    with conn:
        cur = conn.execute("UPDATE skills SET status='off', off_ts=?, off_reason=? WHERE name=?",
                           (now, reason, name))
        if cur.rowcount == 0:
            conn.execute("INSERT INTO skills(name, status, off_ts, off_reason) VALUES (?,?,?,?)",
                         (name, "off", now, reason))
    LOG.info("skill off: %s (%s)", name, reason)
    return f"The skill '{name}' is off and kept as a draft."


# ------------------------------------------------------------------ use
def index(conn: sqlite3.Connection | None = None) -> str:
    """One line per skill that is on, for the system prompt. Empty when there are none."""
    lines: list[str] = []
    for name in on_names():
        try:
            text = (paths.SKILLS_ACTIVE_DIR / f"{name}.md").read_text(encoding="utf-8-sig")
        except OSError:
            continue
        trial = ""
        if conn is not None:
            row = _row(conn, name)
            trial = " (new, on trial)" if row is not None and row["status"] == "trial" else ""
        lines.append(f"- {name}{trial}: {_clip(use_when_of(text), USE_WHEN_MAX)}")
    return "\n".join(lines)


def open_skill(conn: sqlite3.Connection, name: str) -> str:
    """The full text of a skill that is on; counts as one use."""
    name = name.strip().lower()
    if not NAME_RE.fullmatch(name) or not is_on(name):
        return (f"no skill named '{name}' is switched on. Switched on: "
                f"{', '.join(on_names()) or 'none'}")
    text = (paths.SKILLS_ACTIVE_DIR / f"{name}.md").read_text(encoding="utf-8-sig")
    now = time.time()
    with conn:
        conn.execute("UPDATE skills SET uses=uses+1, last_used_ts=? WHERE name=?", (now, name))
        conn.execute("INSERT INTO skill_uses(name, ts) VALUES (?,?)", (name, now))
    return (text[:DRAFT_CHARS] + f"\n\n(When you have used it, add one line with "
            f"skill_outcome, name {name}: what happened. Whether the use went well is counted "
            "by code, from how this waking ends, not by what you report.)")


def grade_uses(conn: sqlite3.Connection, ok: bool, denied: int) -> int:
    """A waking has ended: code writes how the skills it opened did. Returns uses graded.

    Called from the one place every waking is recorded (Journal.record_waking). passed:
    the waking ran to its end and no tool was refused. failed: the waking failed.
    unjudged: it ended, but a tool was refused on the way (that says something went
    wrong, not that the skill was at fault). Coarse on purpose: these are things code
    SEES. What it replaces was Fred's own word, which was "helped" every time.
    """
    verdict = "failed" if not ok else ("passed" if not denied else "unjudged")
    open_uses = conn.execute("SELECT id, name FROM skill_uses WHERE verdict=''").fetchall()
    if not open_uses:
        return 0
    with conn:
        for use in open_uses:
            conn.execute("UPDATE skill_uses SET verdict=?, by='code' WHERE id=?",
                         (verdict, use["id"]))
            if verdict == "passed":
                conn.execute("UPDATE skills SET helped=helped+1 WHERE name=?", (use["name"],))
            elif verdict == "failed":
                conn.execute("UPDATE skills SET failed=failed+1 WHERE name=?", (use["name"],))
    return len(open_uses)


def _passes(conn: sqlite3.Connection, name: str, since: float) -> tuple[int, int]:
    """(uses code graded as passed, different days they fell on) since the skill went on."""
    row = conn.execute(
        "SELECT COUNT(*) n, COUNT(DISTINCT date(ts, 'unixepoch', 'localtime')) d "
        "FROM skill_uses WHERE name=? AND verdict='passed' AND ts >= ?", (name, since)).fetchone()
    return int(row["n"]), int(row["d"])


def _graduate(conn: sqlite3.Connection, row: sqlite3.Row, now: float) -> bool:
    """A trial ends well on code's count only: enough uses that passed, on enough different
    days, and none that failed."""
    if row["status"] != "trial" or row["failed"]:
        return False
    passed, days = _passes(conn, row["name"], row["on_ts"] or 0)
    if passed >= TRIAL_USES and days >= TRIAL_DAYS:
        with conn:
            conn.execute("UPDATE skills SET status='active', failed=0 WHERE name=?",
                         (row["name"],))
        LOG.info("skill trial passed on code's count: %s (%d uses on %d days)",
                 row["name"], passed, days)
        return True
    return False


def outcome(conn: sqlite3.Connection, name: str, result: str, note: str) -> tuple[str, str]:
    """Fred says how a use went. Returns (text for Fred, line for the owner or '').

    His word is a NOTE. "helped" changes no count: whether a use went well is written by
    code when the waking ends (grade_uses). "failed" still counts against the skill, since
    it can only switch a skill off, never keep one on.
    """
    name, result = name.strip().lower(), result.strip().lower()
    if result not in OUTCOMES:
        return f"refused: outcome must be one of {', '.join(OUTCOMES)}", ""
    row = _row(conn, name) if NAME_RE.fullmatch(name) else None
    if row is None or not is_on(name):
        return f"refused: no skill named '{name}' is switched on", ""
    if not row["uses"]:
        return "refused: open it first (open_skill); an outcome is about a real use", ""
    note = " ".join(note.split())[:160]
    last = conn.execute("SELECT id, said FROM skill_uses WHERE name=? ORDER BY id DESC LIMIT 1",
                        (name,)).fetchone()
    with conn:
        if last is not None:
            conn.execute("UPDATE skill_uses SET said=?, note=? WHERE id=?",
                         (result, note, last["id"]))
        if result == "failed" and (last is None or last["said"] != "failed"):
            conn.execute("UPDATE skills SET failed=failed+1 WHERE name=?", (name,))
            if last is not None:
                conn.execute("UPDATE skill_uses SET verdict='failed', by='fred' WHERE id=?",
                             (last["id"],))
    if result != "failed":
        return ("noted. Your note is kept with this use; whether it went well is counted by "
                "code when this waking ends, not from this report"), ""
    row = _row(conn, name)
    limit = TRIAL_FAILS if row["status"] == "trial" else ACTIVE_FAILS
    if row["failed"] < limit:
        return f"noted: failed ({row['failed']} of {limit} before it is switched off)", ""
    switch_off(conn, name, f"{row['failed']} failures" + (f": {note}" if note else ""))
    return (f"noted: failed. That is {row['failed']} failures, so '{name}' is switched off "
            "and kept as a draft; it needs the owner's tap to come back.",
            f"📕 My skill '{name}' switched itself off after {row['failed']} failures. It is "
            "kept as a draft." + (f" Last note: {note}" if note else ""))


def record_of(conn: sqlite3.Connection, name: str, since: float = 0.0) -> dict[str, Any]:
    """Code's count of a skill's uses, and Fred's last note."""
    counts = {r["verdict"]: r["n"] for r in conn.execute(
        "SELECT verdict, COUNT(*) n FROM skill_uses WHERE name=? AND ts >= ? GROUP BY verdict",
        (name, since))}
    note = conn.execute("SELECT note FROM skill_uses WHERE name=? AND note != '' "
                        "ORDER BY id DESC LIMIT 1", (name,)).fetchone()
    return {"uses": sum(counts.values()), "passed": counts.get("passed", 0),
            "failed": counts.get("failed", 0), "unjudged": counts.get("unjudged", 0),
            "note": note["note"] if note else ""}


def keep_card(conn: sqlite3.Connection, payload: dict[str, Any]) -> tuple[str, dict[str, Any]]:
    """The card that asks the owner whether a skill stays on after its trial (code asks it)."""
    name = str(payload.get("name", "")).strip().lower()
    row = _row(conn, name) if NAME_RE.fullmatch(name) else None
    if row is None or row["status"] != "trial" or not is_on(name):
        raise ValueError(f"'{name}' is not a skill on trial")
    seen = record_of(conn, name, row["on_ts"] or 0)
    days = max(1, round((time.time() - (row["on_ts"] or time.time())) / 86400))
    card = (f"My skill '{name}' has been on trial for {days} days and code could not confirm "
            f"that it works: {seen['uses']} uses, {seen['passed']} went well, "
            f"{seen['failed']} failed, {seen['unjudged']} could not be judged.\n"
            f"What it is for: {row['use_when'] or '(no line)'}"
            + (f"\nMy last note on it: {seen['note']}" if seen["note"] else ""))
    return card, {"name": name, "card": card}


def keep(conn: sqlite3.Connection, name: str) -> str:
    """The owner tapped Keep: the skill is established."""
    with conn:
        conn.execute("UPDATE skills SET status='active', failed=0 WHERE name=? AND status='trial'",
                     (name,))
        conn.execute("DELETE FROM kv WHERE key=?", (KEEP_ASKED + name,))
    LOG.info("skill kept by the owner: %s", name)
    return f"The skill '{name}' stays on."


def keep_due(conn: sqlite3.Connection, now: float | None = None) -> list[str]:
    """Skills whose trial is older than TRIAL_MAX_DAYS and that the owner was not asked about."""
    now = time.time() if now is None else now
    due: list[str] = []
    for name in on_names():
        row = _row(conn, name)
        # Only what went on by itself: a skill the owner switched on with his own tap stays on
        # trial until code's count ends it, he switches it off, or it fails out.
        if (row is None or row["status"] != "trial" or row["how"] != "auto"
                or now - (row["on_ts"] or now) < TRIAL_MAX_DAYS * 86400):
            continue
        if conn.execute("SELECT 1 FROM kv WHERE key=?", (KEEP_ASKED + name,)).fetchone() is None:
            due.append(name)
    return due


def keep_asked(conn: sqlite3.Connection, name: str, now: float | None = None) -> None:
    stamp = str(time.time() if now is None else now)
    with conn:
        conn.execute("INSERT INTO kv(key,value) VALUES(?,?) ON CONFLICT(key) DO UPDATE SET value=?",
                     (KEEP_ASKED + name, stamp, stamp))


def housekeeping(conn: sqlite3.Connection, now: float | None = None) -> list[str]:
    """Hourly, no model: end trials that passed, switch off what is not used. Returns the
    lines the owner should get."""
    now = time.time() if now is None else now
    told: list[str] = []
    for name in on_names():
        row = _row(conn, name)
        if row is None:
            continue
        _graduate(conn, row, now)
        # Failures code counted (a waking that used the skill failed) switch it off here.
        limit = TRIAL_FAILS if row["status"] == "trial" else ACTIVE_FAILS
        if row["failed"] >= limit:
            try:
                switch_off(conn, name, f"{row['failed']} failures")
            except (OSError, ValueError) as e:
                LOG.warning("could not switch off failed skill %s: %s", name, e)
                continue
            told.append(f"📕 My skill '{name}' switched itself off after {row['failed']} "
                        "failures. It is kept as a draft.")
            continue
        # Asked about and not kept in time: back to a draft, with nothing held against it.
        asked = conn.execute("SELECT value FROM kv WHERE key=?", (KEEP_ASKED + name,)).fetchone()
        if asked is not None and row["status"] == "trial":
            waiting = conn.execute(
                "SELECT 1 FROM approvals WHERE status='pending' AND action_kind=? AND spec LIKE ?",
                (KEEP_KIND, f'%"name": "{name}"%')).fetchone()
            try:
                long_ago = now - float(asked[0]) > KEEP_WAIT_DAYS * 86400
            except (TypeError, ValueError):
                long_ago = True
            if waiting is None and long_ago:
                try:
                    switch_off(conn, name, "its trial ended without your Keep")
                except (OSError, ValueError) as e:
                    LOG.warning("could not retire skill %s: %s", name, e)
                    continue
                with conn:
                    conn.execute("DELETE FROM kv WHERE key=?", (KEEP_ASKED + name,))
                told.append(f"📕 My skill '{name}' ended its trial without proof that it works "
                            "and without your Keep, so it is a draft again.")
                continue
        last = row["last_used_ts"] or row["on_ts"] or now
        # Only what went on by itself: a skill the owner approved stays until he, Fred or its
        # failures switch it off.
        if row["how"] == "auto" and now - last > UNUSED_DAYS * 86400:
            try:
                switch_off(conn, name, f"not used for {UNUSED_DAYS} days")
            except (OSError, ValueError) as e:
                LOG.warning("could not switch off unused skill %s: %s", name, e)
                continue
            told.append(f"📕 My skill '{name}' was not used for {UNUSED_DAYS} days, so it is "
                        "switched off and kept as a draft.")
    return told


def status_line(conn: sqlite3.Connection) -> str:
    parts = []
    for name in on_names():
        row = _row(conn, name)
        if row is None:
            parts.append(name)
            continue
        uses = f"{row['uses']} use{'' if row['uses'] == 1 else 's'}"
        seen = record_of(conn, name, row["on_ts"] or 0)
        judged = (f", {seen['passed']} went well" + (f", {seen['failed']} failed"
                                                     if seen["failed"] else "")
                  if seen["uses"] else "")
        parts.append(f"{name} ({'trial, ' if row['status'] == 'trial' else ''}{uses}{judged})")
    return "skills on: " + (", ".join(parts) or "none")
