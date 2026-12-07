"""Before a chat reply goes out: did Fred skip a check he could have made?

WHY (2026-11-23): twice in one week Fred met a name he did not know, Claude Fable 5.2, and
answered without looking it up. On 17 Nov he told the owner "there's no such Claude release";
a prompt rule was added (context.knowledge_rule: check before denying, or say you have not
checked). On 23 Nov he used that rule's way out word for word: "I don't recognise the
'Fable' it mentions and haven't looked it up. If you want, I can check." His own memory
held the name three times and he had web search. The owner asked for a fix that ends this.

A rule with an allowed way out gets the way out, so code reads the reply before it is
sent. When the reply admits a check was not made, offers to make one, or says something
does not exist while this waking searched for nothing, Fred gets ONE more turn on the same
session: check now and write the reply again, or answer "KEEP: <reason>" when the check is
long work for his own wakings or cannot be done. A bare way out is what failed before, so
KEEP must give its reason, and a KEEP after no lookup at all is written to his memory,
where his self-critique sees it. At most one extra turn per message; when nothing matches,
nothing changes and it costs nothing.

The word lists were tried on all 88 of Fred's earlier replies to the owner before going live:
they catch both Fable replies and nothing else (a third denial, on 20 Nov, came after a
search, so it does not count).
The cases are kept in tests/test_check_first.py.
"""
from __future__ import annotations

import re
from collections.abc import Iterable

TURNS = 6            # recall, a web search, a read or two, and the reply
SNIPPET_CHARS = 160

_OBJ = r"(?:it|that|this|them|him|her|those|these)"
_FLAGS = re.IGNORECASE

# "I haven't looked it up", "I didn't check", "I don't recognise". Not "without checking":
# on Fred's 88 earlier replies that phrase only ever described a past mistake.
NOT_CHECKED = [re.compile(p, _FLAGS) for p in (
    rf"\b(?:haven'?t|have\s+not|hasn'?t|didn'?t|did\s+not)\s+(?:yet\s+|actually\s+)?"
    rf"(?:looked\s+(?:{_OBJ}\s+)?up|looked\s+into|checked|searched|verified)\b",
    r"\b(?:don'?t|do\s+not)\s+recogni[sz]e\b",
)]

# "If you want, I can check", "want me to look it up?", "shall I search for it?".
OFFER = [re.compile(p, _FLAGS) for p in (
    rf"\b(?:if\s+you(?:'d)?\s+(?:want|like|wish)|want\s+me\s+to|shall\s+I|should\s+I|"
    rf"happy\s+to)\b[^.?!\n]{{0,60}}?\b(?:check|look\s+(?:{_OBJ}\s+)?up|look\s+into|"
    rf"search|verify|find\s+out)\b",
)]

# "There's no such release", "it doesn't exist", "not a real model", "a made-up name".
_THING = (r"(?:model|release|product|tool|version|paper|company|thing|feature|library|"
          r"repo|repository|service|app|account)")
DENIAL = [re.compile(p, _FLAGS) for p in (
    rf"\bno\s+such\s+(?:[\w.-]+\s+){{0,2}}{_THING}\b",
    r"\b(?:does|do)(?:n'?t|\s+not)\s+(?:actually\s+|really\s+|even\s+)?exist\b",
    rf"\b(?:isn'?t|is\s+not|not)\s+a\s+real\s+(?:[\w.-]+\s+){{0,2}}{_THING}\b",
    rf"\b(?:made[- ]up|fabricated|fictional)\s+(?:[\w.-]+\s+)?(?:name|{_THING})\b",
)]

# Tools after which "it does not exist" is a finding, not a guess: a web or paper search,
# a page read, Fred's memory, the owner's other sessions, his files, GitHub.
# Reading the post that mentions the name is not a search for the name.
_LOOKUP_MARKS = ("search", "fetch", "web_url_read", "recall", "query", "github",
                 "read_session", "read_file", "list_dir", "find_files")


# A sentence ends at . ! or ? followed by a space or the end, or at a line break: not at
# the dot inside "5.2" (the first live run quoted "2' and haven't looked it up.").
_END = re.compile(r"[.!?](?=\s|$)|\n")


def _snippet(text: str, match: re.Match[str]) -> str:
    """The sentence the match sits in, cut to a readable length."""
    start = 0
    for m in _END.finditer(text, 0, match.start()):
        start = m.end()
    after = _END.search(text, match.end())
    end = after.end() if after else len(text)
    sentence = " ".join(text[start:end].split())
    return sentence if len(sentence) <= SNIPPET_CHARS else sentence[:SNIPPET_CHARS - 1] + "…"


def searched(used: Iterable[str]) -> bool:
    """True when this waking used a tool that looks something up (not just reads a post)."""
    return any(mark in name.lower() for name in used for mark in _LOOKUP_MARKS)


def reason(reply: str, used: Iterable[str]) -> tuple[str, str] | None:
    """(kind, sentence) for the first unchecked claim in a reply, or None.

    kind is 'not_checked', 'offer' or 'denial'. A denial counts only when this waking
    searched for nothing; an admission or an offer counts whatever else was searched,
    because it names something that was not.
    """
    if not reply.strip():
        return None
    for kind, patterns in (("not_checked", NOT_CHECKED), ("offer", OFFER)):
        for p in patterns:
            m = p.search(reply)
            if m:
                return kind, _snippet(reply, m)
    if not searched(used):
        for p in DENIAL:
            m = p.search(reply)
            if m:
                return "denial", _snippet(reply, m)
    return None


WHY = {
    "not_checked": "says you have not checked something",
    "offer": "offers to check something instead of checking it",
    "denial": "says something does not exist, and you searched for nothing in this "
              "conversation",
}


def prompt(kind: str, sentence: str) -> str:
    """The one extra turn Fred gets. It is code speaking, and he is told so."""
    return (
        "(A note from your own code, not from the owner. He has not seen your reply yet.)\n"
        f"Your reply {WHY[kind]}: \"{sentence}\"\n"
        "the owner asked that you check instead of hedging or offering to check. If a quick "
        "lookup settles it (your memory with recall, then a web search, a read or two), do "
        "it now and write your reply again, complete, exactly as he should receive it. Do "
        "not mention this note. Only if it really needs long work for your own wakings, or "
        "the lookup cannot be done, answer on one line 'KEEP: ' and the reason; your first "
        "reply then goes out as it is, and a KEEP without any lookup is recorded for your "
        "self-critique.")


def kept(text: str) -> str | None:
    """The reason when Fred answered KEEP (the first reply stands), else None.

    Only a short answer that starts with KEEP counts: a rewritten reply that happens to
    begin with the word is longer than a reason line.
    """
    t = text.strip().lstrip("*`\"'").strip()
    if not t.upper().startswith("KEEP") or len(t) > 300:
        return None
    return t[4:].lstrip(" :.-*`\"'").strip()
