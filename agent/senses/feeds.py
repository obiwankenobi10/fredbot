"""Curiosity gathering — the CHEAP half of the curiosity engine (NO LLM).

Runs often. Pulls fresh material from arXiv (free), GitHub (free: new and rising
repositories, and new releases of the ones the owner watches), the web via local SearXNG
(free), and optionally X (paid, hard-capped). Everything is deduped and given a cheap
keyword-overlap relevance score, then parked in feed_items. The brain never runs here;
it only later reads a scored shortlist during ideation. This is what makes "always
exploring" affordable: HTTP calls cost ~nothing, only synthesis costs tokens.

Threading contract (same as mail.py): the sqlite connection belongs to the event loop,
so blocking HTTP runs in a worker thread and returns plain data; all DB writes happen
back on the loop thread.
"""
from __future__ import annotations

import asyncio
import datetime as dt
import json
import re
import time
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from dataclasses import dataclass

from agent.common import secrets_store
from agent.common.config import CompanionConfig
from agent.common.logging_setup import get_logger
from agent.memory.episodic import Journal

LOG = get_logger("companion.feeds", "agent.log")

ARXIV_API = "http://export.arxiv.org/api/query"
SEARXNG_URL = "http://127.0.0.1:8080/search"
GITHUB_API = "https://api.github.com"
ARXIV_PER_QUERY = 10
WEB_PER_QUERY = 6
GITHUB_PER_QUERY = 6
# Books (design decision, 2026-11-28: "research, find, read, collect books by himself like ...
# repos, papers, tweets"). The Open Textbook Library: a free API without a key, and every
# title is openly licensed with a link to its full text, so what Fred collects is legal.
BOOKS_API = "https://open.umn.edu/opentextbooks/textbooks.json"
BOOKS_PER_QUERY = 6
GITHUB_NEW_DAYS = 45          # "new and rising": created in this window, most stars first
GITHUB_NEW_MIN_STARS = 30     # below this a new repository is usually a personal scratchpad
GITHUB_ACTIVE_DAYS = 7        # "established and alive": pushed in this window
GITHUB_ACTIVE_MIN_STARS = 500
X_PER_HANDLE = 5
HTTP_TIMEOUT = 20
_WORD = re.compile(r"[a-z0-9]{3,}")


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    """urllib re-sends request headers to wherever a redirect points. The GitHub calls carry
    The owner's token, so they follow no redirect at all: a moved repository is simply skipped."""

    def redirect_request(self, *args, **kwargs):  # noqa: ANN002, ANN003, ANN201
        return None


_GITHUB_OPENER = urllib.request.build_opener(_NoRedirect)


@dataclass
class FeedItem:
    source: str
    ext_id: str
    title: str
    summary: str
    url: str
    author: str
    score: float


def _score(text: str, keyword_tokens: set[str]) -> float:
    """Cheap relevance with real dynamic range, computed without an LLM call.

    The previous version divided hits by the SIZE OF THE WHOLE VOCABULARY, so an item
    matching 4 of ~18 interest tokens scored 0.22 and nothing could ever approach 1.0.
    Measured over 150 real items: max 0.222, mean 0.084 — no spread, so the shortlist
    could not actually rank and the curiosity drive sat near zero.

    Now: saturating on ABSOLUTE hits (3+ distinct interest terms is a strong match),
    with a small bonus for distinct-term breadth so an item touching several different
    interests outranks one repeating a single term.
    """
    if not keyword_tokens:
        return 0.0
    toks = set(_WORD.findall(text.lower()))
    hits = len(toks & keyword_tokens)
    if not hits:
        return 0.0
    depth = min(1.0, hits / 5.0)           # 5 distinct interest terms == full marks
    breadth = min(0.25, 0.08 * (hits - 1))  # rewards spanning several interests
    return round(min(1.0, 0.75 * depth + breadth), 3)


class FeedGatherer:
    """Non-LLM fetchers writing into feed_items with dedup + relevance prefilter."""

    def __init__(self, cfg: CompanionConfig, journal: Journal) -> None:
        self.cfg = cfg
        self.journal = journal
        self._kw_tokens = {t for kw in cfg.interest_keywords for t in _WORD.findall(kw.lower())}

    # --------------------------------------------------------- fetchers (worker)
    def _fetch_arxiv(self) -> list[FeedItem]:
        query = " OR ".join(f'all:"{kw}"' for kw in self.cfg.interest_keywords[:6])
        params = urllib.parse.urlencode({
            "search_query": query, "sortBy": "submittedDate", "sortOrder": "descending",
            "max_results": ARXIV_PER_QUERY})
        items: list[FeedItem] = []
        with urllib.request.urlopen(f"{ARXIV_API}?{params}", timeout=HTTP_TIMEOUT) as r:
            root = ET.fromstring(r.read())
        ns = {"a": "http://www.w3.org/2005/Atom"}
        for e in root.findall("a:entry", ns):
            title = (e.findtext("a:title", "", ns) or "").strip().replace("\n", " ")
            summary = (e.findtext("a:summary", "", ns) or "").strip().replace("\n", " ")[:500]
            url = (e.findtext("a:id", "", ns) or "").strip()
            authors = ", ".join(a.findtext("a:name", "", ns) or "" for a in e.findall("a:author", ns)[:3])
            items.append(FeedItem("arxiv", url, title, summary, url, authors,
                                  _score(title + " " + summary, self._kw_tokens)))
        return items

    def _fetch_web(self) -> list[FeedItem]:
        items: list[FeedItem] = []
        # Rotate one keyword per day so coverage spreads without ballooning calls.
        idx = dt.date.today().toordinal() % max(1, len(self.cfg.interest_keywords))
        kw = self.cfg.interest_keywords[idx]
        params = urllib.parse.urlencode({"q": f"{kw} 2026", "format": "json"})
        try:
            req = urllib.request.Request(f"{SEARXNG_URL}?{params}",
                                         headers={"User-Agent": "companion/1.0"})
            with urllib.request.urlopen(req, timeout=HTTP_TIMEOUT) as r:
                data = json.load(r)
        except Exception as e:  # noqa: BLE001 - SearXNG may be down; skip web this round
            LOG.warning("web feed fetch failed: %s", type(e).__name__)
            return items
        for res in (data.get("results") or [])[:WEB_PER_QUERY]:
            title = (res.get("title") or "").strip()
            url = (res.get("url") or "").strip()
            summary = (res.get("content") or "").strip()[:400]
            if url:
                items.append(FeedItem("web", url, title or url, summary, url, res.get("engine", ""),
                                      _score(title + " " + summary, self._kw_tokens)))
        return items

    def _fetch_books(self) -> list[FeedItem]:
        """Openly licensed textbooks on one interest keyword a day (rotating, like the web)."""
        kws = self.cfg.interest_keywords
        kw = kws[(dt.date.today().toordinal() + len(kws) // 2) % max(1, len(kws))]
        req = urllib.request.Request(f"{BOOKS_API}?{urllib.parse.urlencode({'q': kw})}",
                                     headers={"User-Agent": "companion/1.0"})
        with urllib.request.urlopen(req, timeout=HTTP_TIMEOUT) as r:
            data = json.load(r)
        return self._book_items(data)

    def _book_items(self, data: dict) -> list[FeedItem]:
        items: list[FeedItem] = []
        for book in (data.get("data") or []):
            url = (book.get("url") or "").strip()
            title = (book.get("title") or "").strip()
            if not url or not title or (book.get("language") or "eng") != "eng":
                continue
            desc = " ".join((book.get("description") or "").split())
            full = next((f.get("url") for f in (book.get("formats") or [])
                         if (f.get("type") or "").upper() == "PDF" and f.get("url")), "")
            authors = ", ".join(
                f"{c.get('first_name') or ''} {c.get('last_name') or ''}".strip()
                for c in (book.get("contributors") or [])[:3])
            summary = (f"[book, {book.get('copyright_year') or 'no year'}, licence: "
                       f"{book.get('license') or 'see its page'}] {desc[:360]}"
                       + (f" Full text: {full}" if full else ""))
            items.append(FeedItem("book", url, title, summary, url, authors,
                                  _score(title + " " + desc, self._kw_tokens)))
            if len(items) >= BOOKS_PER_QUERY:
                break
        return items

    def _github_get(self, path: str, params: dict[str, str] | None = None) -> dict:
        """One GitHub API call with the owner's token (never logged; anonymous without one)."""
        from agent.actions.github_read import _token
        url = f"{GITHUB_API}{path}" + (f"?{urllib.parse.urlencode(params)}" if params else "")
        headers = {"User-Agent": "companion-fred/1.0", "Accept": "application/vnd.github+json",
                   "X-GitHub-Api-Version": "2022-11-28"}
        token = _token()
        if token:
            headers["Authorization"] = f"Bearer {token}"
        with _GITHUB_OPENER.open(urllib.request.Request(url, headers=headers),
                                 timeout=HTTP_TIMEOUT) as r:
            return json.load(r)

    def _repo_item(self, repo: dict, why: str) -> FeedItem:
        name = str(repo.get("full_name", ""))
        desc = " ".join(str(repo.get("description") or "").split())[:300]
        topics = ", ".join((repo.get("topics") or [])[:6])
        stars = int(repo.get("stargazers_count", 0) or 0)
        pushed = str(repo.get("pushed_at", ""))[:10]
        summary = (f"{desc} · {why} · {stars:,} stars · {repo.get('language') or 'n/a'} · "
                   f"last push {pushed}" + (f" · topics: {topics}" if topics else ""))
        # The month of the last push is part of the id: a repository comes back when it has
        # moved on, not every time the same search finds it.
        return FeedItem("github", f"{name}#{pushed[:7]}", f"{name} ({stars:,} stars)", summary,
                        str(repo.get("html_url", "")), name.split("/")[0],
                        min(1.0, _score(f"{name} {desc} {topics}", self._kw_tokens)
                            + (0.1 if stars >= 1000 else 0.0)))

    def _fetch_github(self) -> list[FeedItem]:
        """New and rising repositories on today's keyword, established active ones, and any
        new release of the watched repositories. A failing call skips its part only."""
        items: list[FeedItem] = []
        today = dt.date.today()
        idx = today.toordinal() % max(1, len(self.cfg.interest_keywords))
        kw = self.cfg.interest_keywords[idx]
        searches = (
            (f'"{kw}" in:name,description stars:>{GITHUB_NEW_MIN_STARS} '
             f"created:>{today - dt.timedelta(days=GITHUB_NEW_DAYS)}", "new and rising"),
            (f'"{kw}" in:name,description stars:>{GITHUB_ACTIVE_MIN_STARS} '
             f"pushed:>{today - dt.timedelta(days=GITHUB_ACTIVE_DAYS)}", "established, active"))
        for query, why in searches:
            try:
                data = self._github_get("/search/repositories", {
                    "q": query, "sort": "stars", "order": "desc",
                    "per_page": str(GITHUB_PER_QUERY)})
            except Exception as e:  # noqa: BLE001 - rate limit or network: skip this search
                LOG.warning("github search failed: %s", type(e).__name__)
                continue
            found = [self._repo_item(repo, why) for repo in data.get("items") or []
                     if not repo.get("archived") and not repo.get("fork")]
            # GitHub matches loosely (a keyword in passing): keep what touches an interest.
            items += [item for item in found if item.score > 0]
        for name in self.cfg.github_watch_repos:
            try:
                rel = self._github_get(f"/repos/{name}/releases/latest")
            except Exception:  # noqa: BLE001 - no releases (404) or network: nothing to add
                continue
            tag = str(rel.get("tag_name", ""))
            if not tag:
                continue
            notes = " ".join(str(rel.get("body") or "").split())[:400]
            items.append(FeedItem(
                "github", f"{name}@{tag}", f"{name} released {tag}",
                f"A repository the owner asked you to learn from published {tag} "
                f"({str(rel.get('published_at', ''))[:10]}). Release notes: {notes}",
                str(rel.get("html_url", "")), name.split("/")[0],
                max(0.6, _score(notes, self._kw_tokens))))
        return items

    def _x_reads_today(self) -> int:
        """Paid X reads so far today: the one counter shared with senses/x_reader.py."""
        from agent.senses import x_reader
        return x_reader.reads_today(self.journal.conn)

    def _add_x_reads(self, n: int) -> None:
        from agent.senses import x_reader
        x_reader.add_spend(self.journal.conn, n * x_reader.POST_READ_COST)

    def _fetch_x(self, budget: int) -> tuple[list[FeedItem], int]:
        """Paid: read recent posts from followed handles, up to `budget` reads. Returns
        (items, reads paid for).

        Runs in a worker thread, so it must not touch the database: the connection belongs
        to the main loop's thread. Until 2026-12-02 it wrote the day's counter itself, which
        raises in a worker thread: with paid reading switched on, every run would have paid
        for its reads, crashed before counting them, thrown the posts away and paid again
        at the next run, never reaching the daily cap. (Paid reading was off.)
        """
        import tweepy
        client = tweepy.Client(
            consumer_key=secrets_store.get_secret(secrets_store.X_API_KEY),
            consumer_secret=secrets_store.get_secret(secrets_store.X_API_SECRET),
            access_token=secrets_store.get_secret(secrets_store.X_ACCESS_TOKEN),
            access_token_secret=secrets_store.get_secret(secrets_store.X_ACCESS_TOKEN_SECRET))
        items: list[FeedItem] = []
        spent = 0
        for handle in self.cfg.x_follow_handles:
            if spent >= budget:
                break
            try:
                user = client.get_user(username=handle.lstrip("@"))
                if not user.data:
                    continue
                want = min(X_PER_HANDLE, budget - spent)
                resp = client.get_users_tweets(user.data.id, max_results=max(5, want),
                                               exclude=["retweets", "replies"])
                for tw in (resp.data or [])[:want]:
                    spent += 1
                    text = (tw.text or "").replace("\n", " ")
                    items.append(FeedItem("x", str(tw.id), f"@{handle}: {text[:80]}", text,
                                          f"https://x.com/{handle}/status/{tw.id}", handle,
                                          _score(text, self._kw_tokens)))
            except Exception as e:  # noqa: BLE001 - one handle failing must not stop the rest
                LOG.warning("x read for @%s failed: %s", handle, type(e).__name__)
        return items, spent

    # ------------------------------------------------------------------ persist
    def _store(self, items: list[FeedItem]) -> int:
        added = 0
        with self.journal.conn:
            for it in items:
                cur = self.journal.conn.execute(
                    "INSERT OR IGNORE INTO feed_items(ts, source, ext_id, title, summary, url, "
                    "author, score, status) VALUES (?,?,?,?,?,?,?,?, 'new')",
                    (time.time(), it.source, it.ext_id, it.title, it.summary, it.url,
                     it.author, it.score))
                added += cur.rowcount
        return added

    async def gather(self) -> int:
        """Run all enabled fetchers, store new deduped items. Returns count added. Never raises."""
        all_items: list[FeedItem] = []
        try:
            if self.cfg.arxiv_enabled:
                all_items += await asyncio.to_thread(self._fetch_arxiv)
        except Exception as e:  # noqa: BLE001
            LOG.warning("arxiv gather failed: %s", type(e).__name__)
        try:
            if self.cfg.github_feeds_enabled:
                all_items += await asyncio.to_thread(self._fetch_github)
        except Exception as e:  # noqa: BLE001
            LOG.warning("github gather failed: %s", type(e).__name__)
        if self.cfg.web_feeds_enabled:
            all_items += await asyncio.to_thread(self._fetch_web)
        try:
            if self.cfg.book_feeds_enabled:
                all_items += await asyncio.to_thread(self._fetch_books)
        except Exception as e:  # noqa: BLE001
            LOG.warning("book gather failed: %s", type(e).__name__)
        if self.cfg.x_read_enabled and self.cfg.x_follow_handles:
            budget = max(0, self.cfg.x_read_daily_cap - self._x_reads_today())
            if budget > 0:
                try:
                    x_items, paid = await asyncio.to_thread(self._fetch_x, budget)
                    if paid:
                        self._add_x_reads(paid)      # here, on the thread that owns the DB
                    all_items += x_items
                except Exception as e:  # noqa: BLE001
                    LOG.warning("x gather failed: %s", type(e).__name__)
        added = self._store(all_items)  # DB write on loop thread
        if added:
            LOG.info("feeds: +%d new items (%d fetched)", added, len(all_items))
        return added

    def new_count(self) -> int:
        return self.journal.conn.execute(
            "SELECT COUNT(*) c FROM feed_items WHERE status='new'").fetchone()["c"]
