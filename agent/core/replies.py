"""Reading Fred's own reply: is it a message for the owner, or the word that means "nothing"?

A waking ends with text. Some wakings may answer with one fixed word instead of a message
(QUIET in a waking Fred scheduled, NOTHING in a free waking). The word counts when it is
the whole reply, its first line or its last line. It does not count as the first word of a
sentence: "Nothing urgent, but paper X deserves a look" is a message, and until 2026-12-02
the free waking dropped it. And a reply that ends "... notes saved.\\n\\nQUIET" is silence,
not a message with the word in it (that one reached the owner on 2026-11-28).
"""
from __future__ import annotations


def is_silent(text: str, word: str) -> bool:
    """True when `text` is empty or says `word` as its whole, first or last line."""
    lines = [line.strip().strip(".*_`!\"'").upper() for line in (text or "").splitlines()
             if line.strip()]
    return not lines or lines[0] == word.upper() or lines[-1] == word.upper()
