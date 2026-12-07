"""X (Twitter) posting: approval-gated, dry-run by default, audited.

Reality check (2026): X's free API tier is dead — posting is prepaid pay-per-use
($0.015/post, $0.20 if the text contains a URL). This module stays in DRY-RUN until
The owner provisions OAuth 1.0a keys (setup wizard) AND sets x_enabled=true. Every post
requires a Class B approval (high-impact: typed CONFIRM). The agent never creates
accounts and never auto-replies to other users (X automation rules).
"""
from __future__ import annotations

import asyncio
import datetime as dt
import hashlib
import re
import time
from pathlib import Path
from typing import Any

from agent.common import secrets_store
from agent.common.config import CompanionConfig
from agent.common.logging_setup import get_logger
from agent.memory.episodic import Journal

LOG = get_logger("companion.x", "agent.log")

_URL_RE = re.compile(r"https?://\S+")
POST_CHAR_LIMIT = 280
IDEMPOTENCY_DAYS = 7


POST_COST = 0.015
POST_WITH_URL_COST = 0.200
MEDIA_COST = 0.005  # 'Media Metadata' per docs.x.com pricing


def estimate_cost(text: str) -> float:
    """Cost of ONE post. Verified against docs.x.com/x-api/getting-started/pricing:
    'Post: Create' $0.015 per request, 'Post: Create (with URL)' $0.200 per request.

    Note the surcharge is per REQUEST, so a link-bearing reply costs $0.200 as well —
    putting the link in a reply does NOT dodge the surcharge (see estimate_thread_cost).
    """
    return POST_WITH_URL_COST if _URL_RE.search(text) else POST_COST


def estimate_thread_cost(text: str, reply_text: str | None,
                         has_image: bool = False) -> tuple[float, str]:
    """(total, human-readable breakdown) for a post, optional image, optional reply.

    Shown on the approval card so the real trade-off is visible. The cheapest way to cite
    a source is an IMAGE of the paper's first page: media attaches via media_ids, not as a
    URL in the text, so it avoids the $0.20 URL surcharge entirely (~$0.020 vs $0.200).
    """
    main = estimate_cost(text) + (MEDIA_COST if has_image else 0.0)
    if not reply_text:
        if has_image:
            return main, (f"${main:.3f} = post ${estimate_cost(text):.3f} + image "
                          f"${MEDIA_COST:.3f} — the image cites the paper without a URL, "
                          f"so this avoids the ${POST_WITH_URL_COST:.2f} link surcharge "
                          f"(~{POST_WITH_URL_COST / main:.0f}x cheaper)")
        return main, f"${main:.3f} (single post{' with URL' if main > POST_COST else ''})"
    reply = estimate_cost(reply_text)
    total = main + reply
    note = f"${total:.3f} = main ${main:.3f}" + (f" (incl. image ${MEDIA_COST:.3f})"
                                                 if has_image else "")
    note += f" + reply ${reply:.3f}"
    if reply >= POST_WITH_URL_COST:
        note += (f". The reply carries a URL, which costs ${POST_WITH_URL_COST:.2f} on its "
                 f"own — an image of the first page instead would make this ~$0.020 total.")
    return total, note


class XPoster:
    """The only path to X. post() is called exclusively by the approval executor."""

    def __init__(self, cfg: CompanionConfig, journal: Journal) -> None:
        self.cfg = cfg
        self.journal = journal

    def keys_present(self) -> bool:
        return all(secrets_store.get_secret(s) for s in (
            secrets_store.X_API_KEY, secrets_store.X_API_SECRET,
            secrets_store.X_ACCESS_TOKEN, secrets_store.X_ACCESS_TOKEN_SECRET))

    def _posts_today(self) -> int:
        day_start = dt.datetime.now().replace(hour=0, minute=0, second=0).timestamp()
        row = self.journal.conn.execute(
            "SELECT COUNT(*) n FROM events WHERE kind='action' AND tags LIKE '%x_post%' "
            "AND ts > ?", (day_start,)).fetchone()
        return int(row["n"])

    def _already_posted(self, digest: str) -> bool:
        row = self.journal.conn.execute(
            "SELECT value FROM kv WHERE key=?", (f"x_post_{digest}",)).fetchone()
        return bool(row) and time.time() - float(row["value"]) < IDEMPOTENCY_DAYS * 86400

    def _mark_posted(self, digest: str) -> None:
        with self.journal.conn:
            self.journal.conn.execute(
                "INSERT INTO kv(key, value) VALUES(?, ?) "
                "ON CONFLICT(key) DO UPDATE SET value=excluded.value",
                (f"x_post_{digest}", str(time.time())))

    def _client(self) -> Any:
        import tweepy
        return tweepy.Client(
            consumer_key=secrets_store.get_secret(secrets_store.X_API_KEY),
            consumer_secret=secrets_store.get_secret(secrets_store.X_API_SECRET),
            access_token=secrets_store.get_secret(secrets_store.X_ACCESS_TOKEN),
            access_token_secret=secrets_store.get_secret(secrets_store.X_ACCESS_TOKEN_SECRET))

    def _upload_media(self, image_path: Path) -> str:
        """Upload an image and return its media_id (v1.1 upload endpoint, OAuth 1.0a)."""
        import tweepy
        auth = tweepy.OAuth1UserHandler(
            secrets_store.get_secret(secrets_store.X_API_KEY),
            secrets_store.get_secret(secrets_store.X_API_SECRET),
            secrets_store.get_secret(secrets_store.X_ACCESS_TOKEN),
            secrets_store.get_secret(secrets_store.X_ACCESS_TOKEN_SECRET))
        media = tweepy.API(auth).media_upload(filename=str(image_path))
        return str(media.media_id)

    async def post(self, text: str, reply_text: str | None = None,
                   paper_source: str | None = None) -> str:
        """Post (or dry-run) an approved draft, optionally with an image and/or reply.

        Preferred shape for a paper: link-free text + `paper_source` (an arXiv id/URL or a
        local PDF path) rendered to a first-page image. The image shows the title, authors
        and abstract so people can find the paper, and because media attaches via media_ids
        rather than a URL in the text it costs ~$0.020 instead of $0.200.

        Returns the outcome line for the owner.
        """
        text = text.strip()
        reply_text = (reply_text or "").strip() or None
        image_path: Path | None = None
        if paper_source:
            from agent.actions import paper_image
            image_path = await asyncio.to_thread(paper_image.first_page_image,
                                                 str(paper_source))
        if not text:
            raise ValueError("empty post")
        for label, body in (("post", text), ("reply", reply_text)):
            if body and len(body) > POST_CHAR_LIMIT:
                raise ValueError(f"{label} is {len(body)} chars (limit {POST_CHAR_LIMIT})")
        digest = hashlib.sha256(
            f"{text}\x00{reply_text or ''}\x00{paper_source or ''}".encode()).hexdigest()[:16]
        if self._already_posted(digest):
            return "skipped: identical post already sent recently (idempotency guard)"
        needed = 2 if reply_text else 1        # a thread consumes two of the daily cap
        if self._posts_today() + needed > self.cfg.x_daily_post_cap:
            return f"refused: daily post cap ({self.cfg.x_daily_post_cap}) would be exceeded"
        cost, breakdown = estimate_thread_cost(text, reply_text, has_image=image_path is not None)
        img_note = f"\n  🖼 image: {image_path.name}" if image_path else ""

        if not (self.cfg.x_enabled and self.keys_present()):
            self.journal.record("action", f"[DRY RUN] X post ({breakdown}): {text}"
                                + (f" || IMAGE: {image_path.name}" if image_path else "")
                                + (f" || REPLY: {reply_text}" if reply_text else ""),
                                provenance="user-said", tags="x_post,dry_run")
            self._mark_posted(digest)
            return (f"[DRY RUN — X disabled or keys missing] would have posted ({breakdown}):\n"
                    f"{text}{img_note}"
                    + (f"\n  ↳ reply: {reply_text}" if reply_text else ""))

        def _post_sync() -> tuple[str, str | None]:
            client = self._client()
            # Media is attached by id, so the post text stays URL-free and cheap.
            media_ids = [self._upload_media(image_path)] if image_path else None
            main_id = str(client.create_tweet(text=text, media_ids=media_ids).data.get("id", ""))
            reply_id = None
            if reply_text:
                # in_reply_to_tweet_id threads the reply under our own post.
                reply_id = str(client.create_tweet(
                    text=reply_text, in_reply_to_tweet_id=main_id).data.get("id", ""))
            return main_id, reply_id

        tweet_id, reply_id = await asyncio.to_thread(_post_sync)
        self._mark_posted(digest)
        self.journal.record("action",
                            f"X post published ({breakdown}) id={tweet_id}"
                            + (f" image={image_path.name}" if image_path else "")
                            + (f" reply={reply_id}" if reply_id else "") + f": {text}",
                            provenance="user-said", tags="x_post,published")
        LOG.info("X post published id=%s image=%s reply=%s cost=$%.3f", tweet_id,
                 bool(image_path), reply_id, cost)
        url = f"https://x.com/i/status/{tweet_id}"
        return (f"posted ({breakdown}): {url}"
                + (f"\n  🖼 first page of the paper attached" if image_path else "")
                + ("\n  ↳ reply posted" if reply_id else ""))
