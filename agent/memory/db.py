"""SQLite storage for the companion's life: episodic journal + waking ledger.

WAL mode + busy_timeout from day one (multiple writers: agent tasks, consolidation).
All writes are short transactions; the nightly consolidation runs the backup API.
"""
from __future__ import annotations

import sqlite3
import time
from pathlib import Path

from agent.common import paths

SCHEMA = """
CREATE TABLE IF NOT EXISTS events (
    id INTEGER PRIMARY KEY,
    ts REAL NOT NULL,
    kind TEXT NOT NULL,            -- exchange | fact | action | approval | outcome | reflection | system
    content TEXT NOT NULL,
    provenance TEXT NOT NULL,      -- user-said | web-observed | mail-observed | self-inferred | system
    tags TEXT NOT NULL DEFAULT ''
);
CREATE INDEX IF NOT EXISTS idx_events_ts ON events(ts);
CREATE INDEX IF NOT EXISTS idx_events_kind ON events(kind);

CREATE VIRTUAL TABLE IF NOT EXISTS events_fts USING fts5(
    content, tags, content='events', content_rowid='id'
);
CREATE TRIGGER IF NOT EXISTS events_ai AFTER INSERT ON events BEGIN
    INSERT INTO events_fts(rowid, content, tags) VALUES (new.id, new.content, new.tags);
END;
CREATE TRIGGER IF NOT EXISTS events_ad AFTER DELETE ON events BEGIN
    INSERT INTO events_fts(events_fts, rowid, content, tags) VALUES('delete', old.id, old.content, old.tags);
END;

CREATE TABLE IF NOT EXISTS wakings (
    id INTEGER PRIMARY KEY,
    ts REAL NOT NULL,
    purpose TEXT NOT NULL,
    ok INTEGER NOT NULL,
    cost_usd REAL,
    input_tokens INTEGER,
    output_tokens INTEGER,
    denied_tools INTEGER DEFAULT 0,
    error TEXT
);

CREATE TABLE IF NOT EXISTS approvals (
    id TEXT PRIMARY KEY,           -- short uuid used in callback_data
    ts REAL NOT NULL,
    action_kind TEXT NOT NULL,     -- typed action spec kind
    spec TEXT NOT NULL,            -- JSON action spec (executable after restart)
    evidence TEXT NOT NULL DEFAULT '',
    status TEXT NOT NULL DEFAULT 'pending',  -- pending | approved | denied | expired | executed
                                   -- | failed | withdrawn | applied (went on without asking,
                                   -- Undo available) | undone
    resolved_ts REAL,
    ttl_seconds INTEGER NOT NULL DEFAULT 86400,
    review TEXT NOT NULL DEFAULT ''          -- the second reader's verdict, JSON (reviewer.py)
);

CREATE TABLE IF NOT EXISTS bets (
    id INTEGER PRIMARY KEY,
    ts REAL NOT NULL,              -- when the claim was REGISTERED (before the outcome exists)
    kind TEXT NOT NULL,            -- skill | belief | change | post | prediction | arm
    subject TEXT NOT NULL,         -- skill name / commit sha / tweet id / lesson id / url
    claim TEXT NOT NULL,           -- what Fred expects, in its own words
    metric TEXT NOT NULL,          -- what will be measured
    predicted REAL NOT NULL,       -- the number Fred commits to, BEFORE the fact
    horizon_ts REAL NOT NULL,      -- when it becomes resolvable
    resolver TEXT NOT NULL,        -- name of a pure-Python resolver; never LLM-supplied code
    status TEXT NOT NULL DEFAULT 'open',   -- open|resolved|censored|expired|error
    observed REAL,                 -- written ONLY by code, never by the model
    resolved_ts REAL,
    surprise REAL,                 -- |observed - predicted|; the learning signal
    note TEXT NOT NULL DEFAULT ''
);
CREATE INDEX IF NOT EXISTS idx_bets_status ON bets(status, horizon_ts);

CREATE TABLE IF NOT EXISTS kv (
    key TEXT PRIMARY KEY,
    value TEXT NOT NULL
);

-- Feed inbox: material gathered by cheap NON-LLM fetchers (arxiv/web/x). The brain
-- never touches raw feeds; it reads only a scored, deduped shortlist during ideation.
CREATE TABLE IF NOT EXISTS feed_items (
    id INTEGER PRIMARY KEY,
    ts REAL NOT NULL,               -- when fetched
    source TEXT NOT NULL,           -- arxiv | web | x
    ext_id TEXT NOT NULL,           -- dedup key (platform id or url)
    title TEXT NOT NULL,
    summary TEXT NOT NULL DEFAULT '',
    url TEXT NOT NULL DEFAULT '',
    author TEXT NOT NULL DEFAULT '',
    score REAL NOT NULL DEFAULT 0,  -- cheap keyword-overlap relevance prefilter
    status TEXT NOT NULL DEFAULT 'new',  -- new | processed | dropped
    UNIQUE(source, ext_id)
);
CREATE INDEX IF NOT EXISTS idx_feed_status ON feed_items(status, score);

-- Idea backlog: Fred's own thoughts, so ideation compounds instead of restarting.
CREATE TABLE IF NOT EXISTS ideas (
    id INTEGER PRIMARY KEY,
    ts REAL NOT NULL,
    idea TEXT NOT NULL,
    rationale TEXT NOT NULL DEFAULT '',
    sources TEXT NOT NULL DEFAULT '',   -- urls / feed ids that sparked it
    status TEXT NOT NULL DEFAULT 'open', -- open | shared | shelved | pursued
    score REAL NOT NULL DEFAULT 0
);
CREATE INDEX IF NOT EXISTS idx_ideas_status ON ideas(status, ts);

-- Commitments from the daily self-critique (selfmod/critique.py). Fred writes one through
-- record_critique; only code marks it kept (a matching proposal by due_ts) or missed.
CREATE TABLE IF NOT EXISTS commitments (
    id INTEGER PRIMARY KEY,
    ts REAL NOT NULL,
    due_ts REAL NOT NULL,
    kind TEXT NOT NULL,                  -- code_change | skill_trial
    target TEXT NOT NULL,                -- the slug or skill name a proposal must carry
    deliverable TEXT NOT NULL,
    status TEXT NOT NULL DEFAULT 'open', -- open | kept | missed
    resolved_ts REAL,
    evidence TEXT NOT NULL DEFAULT '',   -- the approval id that kept it
    growth TEXT NOT NULL DEFAULT '',     -- new_capability | improvement (never a repair)
    today_state TEXT NOT NULL DEFAULT '',  -- what Fred cannot do today / today's number
    after_state TEXT NOT NULL DEFAULT '',  -- what it will be able to do / the target
    verified TEXT NOT NULL DEFAULT ''    -- code's check of the claim, set when kept
);
CREATE INDEX IF NOT EXISTS idx_commitments_status ON commitments(status, due_ts);

-- the owner's chat with Fred, each message in full. The journal's 'exchange' events keep only
-- 400 characters of each side (good for keyword search, useless for "what did I just
-- say?"), so a new chat session reads its recent conversation from here instead
-- (memory/context.py conversation_window).
CREATE TABLE IF NOT EXISTS conversation (
    id INTEGER PRIMARY KEY,
    ts REAL NOT NULL,
    role TEXT NOT NULL,                  -- owner | fred
    text TEXT NOT NULL,
    private INTEGER NOT NULL DEFAULT 0   -- written while a file from outside the roots was held
);
CREATE INDEX IF NOT EXISTS idx_conversation_ts ON conversation(ts);

-- Fred's skills (selfmod/skills.py): one row per skill ever drafted through draft_skill or
-- found switched on. The file in skills/active says whether a skill is on; this says where
-- its text came from and how it has done.
CREATE TABLE IF NOT EXISTS skills (
    name TEXT PRIMARY KEY,
    status TEXT NOT NULL,                -- draft | trial | active | off
    use_when TEXT NOT NULL DEFAULT '',   -- the one line that rides in every prompt
    sha256 TEXT NOT NULL DEFAULT '',     -- of the text when drafted / switched on
    drafted_ts REAL,
    outside TEXT NOT NULL DEFAULT '',    -- tools that had brought outside content into the
                                         -- conversation when it was drafted ('' = none)
    on_ts REAL,
    how TEXT NOT NULL DEFAULT '',        -- auto (no approval) | owner (his tap) | legacy
    uses INTEGER NOT NULL DEFAULT 0,     -- times opened with open_skill
    helped INTEGER NOT NULL DEFAULT 0,
    failed INTEGER NOT NULL DEFAULT 0,
    last_used_ts REAL,
    off_ts REAL,                         -- set once switched off; it then needs the owner's tap
    off_reason TEXT NOT NULL DEFAULT ''
);
"""


def connect(db_path: Path | None = None) -> sqlite3.Connection:
    """Open the companion DB with WAL + busy_timeout; creates schema on first use."""
    path = db_path or paths.DB_FILE
    path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(path, timeout=10)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA journal_mode=WAL")
    conn.execute("PRAGMA busy_timeout=5000")
    conn.execute("PRAGMA synchronous=NORMAL")
    conn.executescript(SCHEMA)
    _migrate(conn)
    return conn


# Wakings the owner triggered, by purpose name. Used for rows written before the
# user_initiated column existed, and by callers that record a waking without its result.
# His conversation is never rationed, and it never rations Fred (drives.compute_energy).
USER_INITIATED_PURPOSES: tuple[str, ...] = (
    "chat", "chat-tools", "chat-check", "introduction", "genesis", "rename",
    # test/diagnostic harness purposes, so verification runs don't eat the budget either
    "smoke", "pc-verify", "schema-probe", "selfsched-test", "book-access-test",
)


def _migrate(conn: sqlite3.Connection) -> None:
    """Idempotent column additions — SQLite has no ADD COLUMN IF NOT EXISTS.

    turns: cost is per-TURN, not per-waking (every turn re-reads the whole context), so
    without this the ledger cannot tell an expensive waking from a long one.
    user_initiated (2026-12-02): who started a waking is stored with it. Until then
    drives.compute_energy told by a list of purpose names, and a new name was Fred's by
    default: the follow-up turns of a chat ("chat-tools", "chat-check"), which run on
    the chat model and can use hundreds of thousands of tokens, were charged to Fred's
    own daily allowance.
    """
    if "private" not in {r["name"] for r in conn.execute("PRAGMA table_info(conversation)")}:
        conn.execute("ALTER TABLE conversation ADD COLUMN private INTEGER NOT NULL DEFAULT 0")
        conn.commit()
    have = {r["name"] for r in conn.execute("PRAGMA table_info(wakings)")}
    if "turns" not in have:
        conn.execute("ALTER TABLE wakings ADD COLUMN turns INTEGER DEFAULT 0")
        conn.commit()
    # 2026-12-02: one row per use of a skill, graded by code when the waking ends
    # (selfmod/skills.py). Until then the only record of how a skill did was Fred's own word.
    conn.execute(
        "CREATE TABLE IF NOT EXISTS skill_uses ("
        " id INTEGER PRIMARY KEY, name TEXT NOT NULL, ts REAL NOT NULL,"
        " verdict TEXT NOT NULL DEFAULT '',"      # '' = its waking still runs | passed | failed | unjudged
        " by TEXT NOT NULL DEFAULT '',"           # code | fred (his own 'failed')
        " said TEXT NOT NULL DEFAULT '',"         # what Fred said of this use
        " note TEXT NOT NULL DEFAULT '')")
    conn.commit()
    if "user_initiated" not in have:
        conn.execute("ALTER TABLE wakings ADD COLUMN user_initiated INTEGER DEFAULT 0")
        marks = ",".join("?" * len(USER_INITIATED_PURPOSES))
        conn.execute(f"UPDATE wakings SET user_initiated=1 WHERE purpose IN ({marks})",
                     USER_INITIATED_PURPOSES)
        conn.commit()
    # commitments shipped first without these (live 16:46-evening, 2026-11-08): the
    # critique's commitment must be growth, and code records whether the claim checked out.
    have = {r["name"] for r in conn.execute("PRAGMA table_info(commitments)")}
    for column in ("growth", "today_state", "after_state", "verified"):
        if column not in have:
            conn.execute(f"ALTER TABLE commitments ADD COLUMN {column} TEXT NOT NULL DEFAULT ''")
    conn.commit()
    # 2026-11-22: a second reader's verdict is stored with each proposal (selfmod/reviewer.py).
    if "review" not in {r["name"] for r in conn.execute("PRAGMA table_info(approvals)")}:
        conn.execute("ALTER TABLE approvals ADD COLUMN review TEXT NOT NULL DEFAULT ''")
        conn.commit()


def backup(conn: sqlite3.Connection | None = None) -> Path:
    """SQLite online backup into state/backups, rotating the oldest beyond 14.

    conn=None opens a connection of its own: that is how the nightly job calls it, from
    a worker thread (the copy of the whole database used to run on the main loop).
    """
    paths.BACKUPS_DIR.mkdir(parents=True, exist_ok=True)
    stamp = time.strftime("%Y%m%d_%H%M%S")
    dest = paths.BACKUPS_DIR / f"companion_{stamp}.sqlite"
    own = conn is None
    source = connect() if own else conn
    target = sqlite3.connect(dest)
    try:
        source.backup(target)
    finally:
        target.close()
        if own:
            source.close()
    backups = sorted(paths.BACKUPS_DIR.glob("companion_*.sqlite"))
    for old in backups[:-14]:
        old.unlink(missing_ok=True)
    return dest
