"""Which tools have put outside content into the conversation that is running now.

WHY: since 2026-11-22 a skill Fred writes can switch itself on without the owner's approval
(selfmod/skills.py). Text written right after Fred read a web page, a post, a repository
or a file may carry that source's instructions instead of Fred's own conclusions, and a
skill is text Fred will later follow. So code remembers, per conversation, whether
anything from outside has been read, and a skill written after that point never goes on
by itself: it goes to the owner as a card.

The gate calls note() for every tool it allows (agent/core/approval.py), so there is one
place and no tool can be forgotten: a tool counts as outside unless it is listed below as
touching only Fred's own state. One waking runs at a time (Brain's lock), so module state
is enough WHILE a waking runs: Brain resets it under that lock when a waking starts,
carries it across a resumed chat session (whose transcript still holds what was read
earlier that day), and copies it onto the waking's result before the lock is released.
Code that runs after a waking reads the result, never this module: by then the next
waking may have reset it (that happened until 2026-12-02).

Text that is already IN a waking's prompt is behind no tool call, so the caller names it
(Brain.waking outside=...): feed items in an explore waking, a link or a long paste in a
chat, chat lines in the monthly hindsight, and a self-wakeup whose note was written after
outside reading (the runtime carries that over).

Known gap, accepted: what Fred stored in his own memory from an outside source and reads
back later (recall) counts as his own.
So does the weekly reflection's digest, which holds only his own failure, refusal and
outcome lines. The second reader (selfmod/reviewer.py) is what stands behind that.
"""
from __future__ import annotations

from pathlib import Path

OWN = "mcp__companion__"
# Tools that read or write only Fred's own state.
INSIDE: frozenset[str] = frozenset(OWN + name for name in (
    "remember", "recall", "update_user_model", "update_goals", "update_persona",
    "schedule_wakeup", "propose_change", "withdraw_proposal", "draft_skill", "open_skill",
    "skill_outcome", "skill_off", "record_idea", "register_bet", "list_resolvers",
    "my_scoreboard", "request_capability", "list_capabilities", "record_critique",
    "close_queue_item", "stage_code_change", "ask_to_use_tool", "schedule_reading",
))

# The mark for "this conversation holds the content of a file from outside Fred's two
# project roots" (agent/core/pc_tools.py, the wide zone, since 2026-12-02). It is one of the
# outside names, so it is carried across a resumed chat session with them, and a skill
# written after it needs the owner's tap like after any other outside reading. On top of that
# the gate reads it (approval.Gate): while it is set, tools that send text to an address
# outside the PC are refused, because that is how a private file would leave it.
PRIVATE = "files outside my project folders"

_seen: list[str] = []
# Every tool this waking used, Fred's own included, in order (not carried across a resumed
# session). check_first.py reads it: "it does not exist" after a search is a finding,
# without one it is a guess.
_used: list[str] = []


def reset(carried: list[str] | None = None, used: list[str] | None = None) -> None:
    """A new conversation starts (or a session is resumed with what it had read before).

    carried: outside names the conversation already holds. used: the tools a waking called
    that this one continues (a follow-up turn), so "did he look anything up" is answered
    over the whole exchange. Brain passes both from the earlier waking's own result.
    """
    _seen.clear()
    _used.clear()
    for name in carried or []:
        if isinstance(name, str) and name and name not in _seen:
            _seen.append(name[:60])
    _used.extend(name[:60] for name in used or [] if isinstance(name, str) and name)


def note(tool_name: str) -> None:
    """The gate allowed this tool call."""
    _used.append(tool_name.split("__")[-1][:60] or tool_name[:60])
    if tool_name in INSIDE:
        return
    short = tool_name.split("__")[-1][:60] or tool_name[:60]
    if short not in _seen:
        _seen.append(short)


# How a memory stored under the mark is labelled (journal provenance). A prompt that shows
# such a memory, and a recall that returns one, carry the mark on (runtime.chat,
# companion_tools.recall).
PRIVATE_PROVENANCE = "private-file"
# The label as it stands in a prompt. Brain looks for it in every prompt and system prompt
# (one place), so whatever shows a labelled text to a waking marks that waking.
PRIVATE_LABEL = f"|{PRIVATE_PROVENANCE}]"
# Put in front of every journal entry written under the mark (memory/episodic.py). The
# label is part of the text itself, so it reaches the next reader whichever code shows the
# entry: the memory snippet, the consolidation dump, the critique's digest, the brief.
# (Audit round 2: entries were labelled in a column that only two of nine readers printed.)
PRIVATE_PREFIX = f"[written after reading a private file{PRIVATE_LABEL} "


# Has ANY waking ever held the mark? From then on Fred's own database and logs may hold
# what such a waking wrote, and they can be read raw, past every label: a SELECT on the
# conversation table, a slice of a journal entry, a line of the log (audit round 3). So
# pc_tools sets the mark when one of those stores is read, once this file exists. A file
# and not a database row: the file tools must not need the database to ask.
EVER_FILE: Path | None = None       # None = <state folder>/private_written; tests set their own
_ever: list[bool] = [False]


def _ever_file() -> Path:
    if EVER_FILE is not None:
        return EVER_FILE
    from agent.common import paths
    return paths.STATE_DIR / "private_written"


def ever_private() -> bool:
    """True once any waking has held the mark. If it cannot be told, yes."""
    if _ever[0]:
        return True
    try:
        _ever[0] = _ever_file().exists()
    except OSError:
        return True
    return _ever[0]


def note_private() -> None:
    """A file from outside the two project roots was read into this conversation."""
    if PRIVATE not in _seen:
        _seen.append(PRIVATE)
    if not _ever[0]:
        try:
            marker = _ever_file()
            if not marker.exists():
                marker.parent.mkdir(parents=True, exist_ok=True)
                marker.write_text("A waking read a file from outside the project folders. "
                                  "From here on, reading state/ or logs/ sets the mark "
                                  "(agent/core/taint.py).\n", encoding="utf-8")
            _ever[0] = True
        except OSError:
            pass                    # ever_private() answers yes when it cannot read this


def private() -> bool:
    """True while this conversation holds content read from outside the project roots."""
    return PRIVATE in _seen


def held(result: object) -> bool:
    """True when a finished waking held such content. For code that runs AFTER a waking
    and stores its text: by then this module's state is cleared, the result still knows."""
    return PRIVATE in (getattr(result, "outside", None) or [])


def outside() -> list[str]:
    """Short names of the tools that brought outside content into this conversation."""
    return list(_seen)


def used() -> list[str]:
    """Short names of every tool this waking used so far, Fred's own included."""
    return list(_used)
