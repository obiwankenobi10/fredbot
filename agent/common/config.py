"""Companion configuration: one JSON file, no secrets in it, atomic writes.

Secrets live in the Credential Locker (see secrets_store). This file holds only
non-secret operational settings. The wizard and the agent both read/write through
this module so the schema stays in one place.
"""
from __future__ import annotations

import os
from dataclasses import asdict, dataclass, field
from typing import Any

from agent.common import paths
from agent.common.atomic import atomic_write_json, read_json


@dataclass
class CompanionConfig:
    """All non-secret settings. Every field has a sane default so a missing/partial
    config file can never prevent boot."""

    # Brain, by design decision of 2026-11-17: Opus 5.5 for his conversations (wakings he
    # triggers: chats, first contact), Sonnet 5.5 for Fred's own wakings, both at high
    # effort. Before that it was Sonnet 5 for everything. Brain.waking picks the pair.
    model_id: str = "claude-sonnet-5-5"
    reasoning_effort: str = "high"
    chat_model_id: str = "claude-opus-5-5"
    chat_reasoning_effort: str = "high"
    # The second reader of Fred's proposals (selfmod/reviewer.py): one tool-free call per
    # proposal. The chat model by default, so it usually differs from the model that wrote
    # the proposal in one of Fred's own wakings. Changing it means running the exam again
    # (tools/reviewer_exam.py); until then no skill goes on without the owner's tap.
    reviewer_enabled: bool = True
    reviewer_model_id: str = "claude-opus-5-5"
    reviewer_effort: str = "high"
    cli_path: str | None = None            # path to claude.exe; None = the SDK finds its own
    waking_max_turns: int = 15
    # Runaway-loop backstop for AUTONOMOUS wakings only — the owner's own messages always run
    # (see Brain.waking user_initiated). The real limiter is the subscription rate limit
    # plus the attention loop's 45-min floor, so this is set generously.
    daily_waking_budget: int = 400
    session_token_cap: int = 60_000        # same-day resumed thread cap before forced summarize+reset

    # Owner binding (filled by the runtime binding flow, not by hand)
    authorized_user_id: int | None = None
    authorized_chat_id: int | None = None
    owner_display_name: str = "Owner"
    introduced: bool = False               # first-contact hello sent to the owner yet?

    # Cadence
    morning_brief_hour: int = 9
    consolidation_hour: int = 3
    self_critique_hour: int = 20           # daily self-critique (selfmod/critique.py)
    research_cycles_per_day: int = 2
    proactive_pings_per_day: int = 6
    quiet_hours: tuple[int, int] = (0, 9)  # [start, end) local hours: no proactive contact
    yield_mode: bool = True                # skip discretionary wakings while interactive claude runs

    # Mail
    mail_enabled: bool = False             # flipped on when the app password is provisioned
    mail_address: str = ""
    mail_poll_seconds: int = 120

    # X posting (dormant until keys provisioned + the owner enables)
    x_enabled: bool = False
    x_daily_post_cap: int = 5

    # Curiosity engine — cheap gathering (no LLM) feeds periodic batched ideation.
    interest_keywords: list[str] = field(default_factory=lambda: [
        "AI agents", "autonomous agents", "LLM", "agent memory", "self-improvement",
        "knowledge management", "reinforcement learning",
    ])
    feed_gather_hours: float = 3.0          # how often the cheap fetchers run
    ideation_min_batch: int = 5             # skip ideation unless >= this many new items
    # Metabolism: Fred's daily token allowance for SELF-DIRECTED activity, spent at its
    # own discretion by the attention loop. The owner's conversations are never charged
    # against it. Fred rides his Claude SUBSCRIPTION, so the true limiter is that plan's
    # rate limit — this budget exists to keep Fred from racing it. Measured: a free waking
    # runs ~25-30k tokens, so 2M ≈ 60-80 self-directed wakings/day (well above what the
    # attention loop's 45-min floor can even reach). Lower it if Fred ever competes with
    # The owner's own interactive work.
    daily_token_energy: int = 2_000_000
    # Design decision, 2026-11-28: "no budget for reading a book". A reading session (a waking with
    # only the book reader and Fred's notes) is left out of the daily energy and of the
    # count of autonomous wakings. False = it counts like any other waking of his own.
    free_book_reading: bool = True
    # Servers on which Fred may ASK (by card, your tap) for a tool that runs code or
    # database statements, e.g. ["sqlite-mcp"]. Empty = none. Such a tool can reach
    # anything on the PC, so opening a server here is a decision of its own
    # (agent/actions/tool_call.py).
    code_tool_servers: list[str] = field(default_factory=list)
    # More folders Fred may READ, beyond his two project roots, your projects folder and
    # the open parts of ~/.claude (agent/core/pc_tools.py, the wide zone). Full paths, e.g.
    # ["D:\\research"]. Each folder is your decision: what Fred
    # reads there reaches his model, and dot-folders, secret-named files and private
    # matters inside it stay closed. Empty = none.
    extra_read_roots: list[str] = field(default_factory=list)
    autonomy_enabled: bool = True           # drive-driven free wakings (vs pure clockwork)
    arxiv_enabled: bool = True              # free
    web_feeds_enabled: bool = True          # free (SearXNG)
    book_feeds_enabled: bool = True         # free (Open Textbook Library, open licences)
    # GitHub repositories as a source of their own (design decision, 2026-11-22: in three weeks the
    # feed held 989 items and not one repository; 137 papers were saved against 17 repos).
    # Free: GitHub's search API with the owner's token. New and rising repositories on the
    # interest keywords, plus each new release of the repositories below.
    github_feeds_enabled: bool = True
    github_watch_repos: list[str] = field(default_factory=lambda: [
        "openclaw/openclaw", "NousResearch/hermes-agent", "HKUDS/nanobot",
        "nanocoai/nanoclaw"])
    # X reading is PAID ($0.005/post read) — off until handles are set.
    x_read_enabled: bool = False
    x_follow_handles: list[str] = field(default_factory=list)   # e.g. ["karpathy", "ylecun"]
    x_read_daily_cap: int = 50             # hard ceiling on paid reads/day (~$0.25)
    x_read_max_per_run: int = 40           # never spend the whole day in one call

    # Ops
    heartbeat_seconds: int = 30
    use_dev_bot: bool = False              # tests use the dev bot token slot to avoid HTTP 409

    extra: dict[str, Any] = field(default_factory=dict)  # forward-compat bucket

    def model_for(self, *, chat: bool) -> tuple[str, str]:
        """The (model, effort) pair for a waking: the chat pair when the owner triggered it."""
        if chat:
            return self.chat_model_id, self.chat_reasoning_effort
        return self.model_id, self.reasoning_effort


def load() -> CompanionConfig:
    """Load config.json, tolerating missing file and unknown/missing keys."""
    raw = read_json(paths.CONFIG_FILE, default={}) or {}
    known = {f: raw[f] for f in CompanionConfig.__dataclass_fields__ if f in raw}
    if "quiet_hours" in known and isinstance(known["quiet_hours"], list):
        known["quiet_hours"] = tuple(known["quiet_hours"])
    cfg = CompanionConfig(**known)
    cfg.extra.update({k: v for k, v in raw.items() if k not in CompanionConfig.__dataclass_fields__})
    _apply_env(cfg)
    return cfg


def _apply_env(cfg: CompanionConfig) -> None:
    """Model choices from the environment (.env): they win over config.json.

    FRED_MODEL sets every model (Fred's own wakings, the owner's chats, the second reader);
    FRED_CHAT_MODEL and FRED_REVIEWER_MODEL refine it. FRED_EFFORT sets every effort level;
    an empty FRED_EFFORT sends none, for models that do not take one.
    """
    model = os.environ.get("FRED_MODEL", "").strip()
    if model:
        cfg.model_id = cfg.chat_model_id = cfg.reviewer_model_id = model
    if os.environ.get("FRED_CHAT_MODEL", "").strip():
        cfg.chat_model_id = os.environ["FRED_CHAT_MODEL"].strip()
    if os.environ.get("FRED_REVIEWER_MODEL", "").strip():
        cfg.reviewer_model_id = os.environ["FRED_REVIEWER_MODEL"].strip()
    if "FRED_EFFORT" in os.environ:
        effort = os.environ["FRED_EFFORT"].strip() or None
        cfg.reasoning_effort = cfg.chat_reasoning_effort = cfg.reviewer_effort = effort  # type: ignore[assignment]


def save(cfg: CompanionConfig) -> None:
    """Persist config atomically."""
    data = asdict(cfg)
    data["quiet_hours"] = list(data["quiet_hours"])
    extra = data.pop("extra", {})
    data.update(extra)
    atomic_write_json(paths.CONFIG_FILE, data)
