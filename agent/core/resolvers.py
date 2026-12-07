"""Outcome resolvers — the only things in the system allowed to say what happened.

THE RULE THIS FILE ENFORCES: the LLM proposes, code disposes. Fred registers a claim and a
predicted number BEFORE acting; one of these functions later measures reality and writes
the answer. Fred may read and interpret resolved bets; it can never produce an `observed`
value, and it cannot supply resolver code — only pick a name from RESOLVERS below.

Why so strict: asking a model to grade its own work does not work, and does not get better
by asking a bigger model. Measured on a live memory bank, a frontier LLM re-grader recovered
+0.10 of a +0.75 oracle ceiling and a weaker judge actively damaged it (-0.16), while a
decorrelated retrieval channel recovered +0.59 (arXiv:2608.00017). So every resolver here
is deterministic and its errors are independent of the model's: HTTP status, string
presence, arithmetic over the ledger. No LLM is invoked anywhere in this file.

Each resolver: (bet_row, journal) -> float | None
    float -> the observed value
    None  -> genuinely unresolvable (censored). NOT the same as zero, and never treated
             as failure: silence and absence must not be scored as a bad outcome.
"""
from __future__ import annotations

import json
import re
import sqlite3
import statistics
import time
import urllib.error
import urllib.request
from typing import Any, Callable

from agent.common.logging_setup import get_logger

LOG = get_logger("companion.resolvers", "agent.log")

UA = ("Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
      "(KHTML, like Gecko) Chrome/128.0 Safari/537.36")
HTTP_TIMEOUT = 25


def public_address(url: str) -> bool:
    """True for a plain public web address: the rule every other fetch of Fred's obeys
    (capabilities.url_rule: http or https, a host that looks up to public addresses only).

    WHY (2026-12-02, Gemini review C-03): the address of a bet comes from Fred, and so from
    whatever he read. Without this check a bet on http://127.0.0.1:8080/... made this job
    fetch pages inside this PC and report back whether they answered and what they held.
    """
    from agent.core import capabilities
    return not isinstance(capabilities.url_rule({"url": url}), str)


class _PublicRedirects(urllib.request.HTTPRedirectHandler):
    """Follow a redirect only to another public address."""

    def redirect_request(self, req: Any, fp: Any, code: int, msg: str, headers: Any,
                         newurl: str) -> Any:
        if not public_address(newurl):
            raise urllib.error.URLError("redirect to an address that is not public")
        return super().redirect_request(req, fp, code, msg, headers, newurl)


_OPENER = urllib.request.build_opener(_PublicRedirects)


def _fetch(url: str, timeout: int = HTTP_TIMEOUT) -> tuple[int | None, str]:
    """GET a public URL. Returns (status, body-text). Never raises."""
    if not public_address(url):
        return None, ""
    try:
        req = urllib.request.Request(url, headers={"User-Agent": UA})
        with _OPENER.open(req, timeout=timeout) as r:
            return r.status, r.read(400_000).decode("utf-8", "replace")
    except urllib.error.HTTPError as e:
        return e.code, ""
    except Exception:  # noqa: BLE001 - a dead link is data, not an error
        return None, ""


def _exists(url: str) -> float | None:
    """1.0 if a page is really there, 0.0 ONLY on a definitive 404, None otherwise.

    Rate limits, blocks and network faults must never be read as "this does not exist" —
    that is the same censored-vs-negative distinction the whole ledger depends on.
    """
    status, _ = _fetch(url)
    if status in (404, 410):
        return 0.0
    if status is not None and 200 <= status < 400:
        return 1.0
    return None


# --------------------------------------------------------------- external signals
def x_engagement(bet: sqlite3.Row, journal: Any) -> float | None:
    """Likes + replies on one of Fred's own posts. Free: X's public embed endpoint.

    subject = the post id. This is the signal Fred said it lacked ("your silence is the
    only signal") while the numbers were already arriving and being discarded.
    """
    tid = re.sub(r"\D", "", str(bet["subject"] or ""))
    if not tid:
        return None
    status, body = _fetch(f"https://cdn.syndication.twimg.com/tweet-result?id={tid}"
                          f"&lang=en&token=a")
    if status != 200 or not body:
        return None                      # deleted/unavailable: censored, not zero
    try:
        d = json.loads(body)
    except ValueError:
        return None
    return float((d.get("favorite_count") or 0) + (d.get("conversation_count") or 0))


def link_alive(bet: sqlite3.Row, journal: Any) -> float | None:
    """1.0 if the URL Fred cited actually resolves, 0.0 if the server says it is gone.

    A network fault, a rate limit or a block is not "dead": it is no answer (None), like
    in every other measurement here. Until 2026-12-02 those were scored as 0.0.
    """
    url = str(bet["subject"] or "").strip()
    if not url.startswith("http"):
        return None
    return _exists(url)


def citation_exists(bet: sqlite3.Row, journal: Any) -> float | None:
    """1.0 if a cited arXiv paper or GitHub repo genuinely exists, else 0.0.

    Catches the most consequential failure mode for a research agent: confidently citing
    something that was never real.
    """
    subject = str(bet["subject"] or "").strip()
    arx = re.search(r"(\d{4}\.\d{4,5})", subject)
    if arx and ("arxiv" in subject.lower() or subject == arx.group(1)):
        return _exists(f"https://arxiv.org/abs/{arx.group(1)}")
    gh = re.search(r"github\.com/([\w.-]+/[\w.-]+?)(?:\.git|/|$)", subject)
    if gh:
        # Deliberately the HTML page, NOT api.github.com: the unauthenticated API answers
        # 403 for real and fake repos alike (measured), which would report a genuine repo
        # as nonexistent — a false "you made this up" is worse than no check at all.
        return _exists(f"https://github.com/{gh.group(1)}")
    return None


def claim_grounded(bet: sqlite3.Row, journal: Any) -> float | None:
    """1.0 if the exact text Fred quoted really appears at the source URL.

    note holds 'url||quoted text'. This is literal grounding: the fingerprint of a value
    copied from a wrongly-trusted memory is that it is NOT present in the actual source.
    """
    raw = str(bet["note"] or "")
    if "||" not in raw:
        return None
    url, quote = raw.split("||", 1)
    quote = " ".join(quote.split()).strip().lower()
    if not quote or not url.startswith("http"):
        return None
    status, body = _fetch(url.strip())
    if status != 200 or not body:
        return None
    haystack = " ".join(re.sub(r"<[^>]+>", " ", body).split()).lower()
    if quote in haystack:
        return 1.0
    # Fall back to a generous overlap test so trivial reformatting is not scored as a lie.
    words = [w for w in quote.split() if len(w) > 3]
    if not words:
        return None
    hits = sum(1 for w in words if w in haystack)
    return 1.0 if hits / len(words) >= 0.8 else 0.0


# --------------------------------------------------------------- internal telemetry
def waking_health(bet: sqlite3.Row, journal: Any) -> float | None:
    """Success rate of a given waking purpose since the bet was registered.

    subject = the purpose (e.g. 'explore'). Pure arithmetic over Fred's own ledger.
    """
    purpose = str(bet["subject"] or "").strip()
    if not purpose:
        return None
    row = journal.conn.execute(
        "SELECT COUNT(*) n, COALESCE(SUM(ok),0) good FROM wakings "
        "WHERE purpose=? AND ts >= ?", (purpose, bet["ts"])).fetchone()
    if not row or not row["n"]:
        return None                       # nothing happened yet: censored, not failure
    return float(row["good"]) / float(row["n"])


def tool_denial_rate(bet: sqlite3.Row, journal: Any) -> float | None:
    """Average denied tool calls per waking since registration — friction Fred can fix."""
    row = journal.conn.execute(
        "SELECT COUNT(*) n, COALESCE(SUM(denied_tools),0) d FROM wakings WHERE ts >= ?",
        (bet["ts"],)).fetchone()
    if not row or not row["n"]:
        return None
    return float(row["d"]) / float(row["n"])


def cost_stable(bet: sqlite3.Row, journal: Any) -> float | None:
    """1.0 if a purpose's token cost stayed near its trailing median, 0.0 if it blew up.

    subject = purpose. Guards the failure we already hit once: an explore waking silently
    growing from 26k to 564k tokens.
    """
    purpose = str(bet["subject"] or "").strip()
    # Two queries: one list of the newest 20 held no baseline at all once 18 wakings had
    # run since the bet, and the bet then expired unmeasured.
    recent = [r["tok"] for r in journal.conn.execute(
        "SELECT input_tokens + output_tokens AS tok FROM wakings WHERE purpose=? AND ts >= ? "
        "ORDER BY ts DESC LIMIT 200", (purpose, bet["ts"])) if r["tok"]]
    baseline = [r["tok"] for r in journal.conn.execute(
        "SELECT input_tokens + output_tokens AS tok FROM wakings WHERE purpose=? AND ts < ? "
        "ORDER BY ts DESC LIMIT 20", (purpose, bet["ts"])) if r["tok"]]
    if not recent or len(baseline) < 3:
        return None
    median = statistics.median(baseline)
    if median <= 0:
        return None
    return 1.0 if max(recent) <= 2.0 * median else 0.0


def idea_survived(bet: sqlite3.Row, journal: Any) -> float | None:
    """1.0 if an idea Fred recorded is still open/pursued rather than shelved.

    subject = the idea id. A weak signal on its own; useful in aggregate.
    """
    try:
        idea_id = int(str(bet["subject"]).strip())
    except (TypeError, ValueError):
        return None
    row = journal.conn.execute("SELECT status FROM ideas WHERE id=?", (idea_id,)).fetchone()
    if not row:
        return None
    return 0.0 if row["status"] == "shelved" else 1.0


# The whitelist. Fred may name one of these; it can never supply the code behind it.
RESOLVERS: dict[str, Callable[[sqlite3.Row, Any], float | None]] = {
    "x_engagement": x_engagement,
    "link_alive": link_alive,
    "citation_exists": citation_exists,
    "claim_grounded": claim_grounded,
    "waking_health": waking_health,
    "tool_denial_rate": tool_denial_rate,
    "cost_stable": cost_stable,
    "idea_survived": idea_survived,
}

RESOLVER_HELP = {
    "x_engagement": "likes+replies on one of your posts (subject = post id)",
    "link_alive": "does a URL you cited still resolve (subject = url)",
    "citation_exists": "does a cited arXiv id or GitHub repo actually exist (subject = id/url)",
    "claim_grounded": "does your quoted text really appear at the source "
                      "(note = 'url||the exact quote')",
    "waking_health": "success rate of a waking purpose since now (subject = purpose)",
    "tool_denial_rate": "average denied tool calls per waking since now",
    "cost_stable": "did a purpose's token cost stay near its median (subject = purpose)",
    "idea_survived": "is an idea still alive rather than shelved (subject = idea id)",
}
