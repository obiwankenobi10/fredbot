"""Masking of credential-shaped text before it reaches Fred's context.

One place for the shapes, used by two readers:

- agent/actions/session_history.py (the owner's Claude conversations): `mask()`.
- agent/core/pc_tools.py and file_readers.py, for files outside Fred's two project roots
  (design decision, 2026-12-02: Fred may read more of the PC): `mask_file_text()`, which also covers
  the forms a secret takes in files: JSON and YAML pairs, addresses with a password in
  them, key blocks, long opaque strings, recovery phrases, and anything opaque on a line
  that talks about a key.

A false positive costs a few masked characters. A miss puts a key into a model's context,
so this errs wide. It reduces exposure; it is not the boundary. The boundary is the list of
folders, closed places and secret file names in pc_tools.py. The adversarial audit of
2026-12-02 found what the first version missed (a passphrase, UUID-shaped keys, a Basic
header, netrc lines, 12-word phrases, every unquoted value in notes and scripts); each is
a case in tests/test_wide_read.py.
"""
from __future__ import annotations

import re

MASK = "[secret masked]"

# Shapes of credentials, wherever they stand.
SHAPES: tuple[re.Pattern[str], ...] = tuple(re.compile(p) for p in (
    r"-----BEGIN [A-Z ]*PRIVATE KEY-----[\s\S]*?-----END [A-Z ]*PRIVATE KEY-----",
    r"\bgh[pousr]_[A-Za-z0-9]{20,}",
    r"\bgithub_pat_[A-Za-z0-9_]{20,}",
    r"\bsk-[A-Za-z0-9_\-]{20,}",
    r"\bxox[abprs]-[A-Za-z0-9\-]{10,}",
    r"\bAKIA[0-9A-Z]{16}\b",
    r"\bAIza[0-9A-Za-z_\-]{35}",
    r"\bgsk_[A-Za-z0-9]{20,}",
    r"\bnvapi-[A-Za-z0-9_\-]{20,}",
    r"\btvly-[A-Za-z0-9\-]{20,}",
    r"\bhf_[A-Za-z0-9]{30,}",
    r"\bpplx-[A-Za-z0-9]{20,}",
    r"\beyJ[A-Za-z0-9_\-]{10,}\.[A-Za-z0-9_\-]{10,}\.[A-Za-z0-9_\-]{10,}",
    r"\b\d{8,10}:AA[A-Za-z0-9_\-]{30,}",                      # Telegram bot token
    r"(?i)\bbearer\s+[A-Za-z0-9._\-]{20,}",
))
# name = value / name: value in running text. The name stays readable.
KEY_VALUE = re.compile(
    r"(?i)\b([A-Za-z_]*(?:api[_-]?key|secret|token|password|passwd|pwd)[A-Za-z_]*)"
    r"(\s*[:=]\s*)(['\"]?)([^\s'\"]{8,})")

# ---- forms found in files -------------------------------------------------------------
# A key block, also when the page ends before its END line.
_KEY_BLOCK = re.compile(r"-----BEGIN (?:[A-Z ]*PRIVATE KEY|PGP PRIVATE KEY BLOCK)-----"
                        r"[\s\S]*?(?:-----END (?:[A-Z ]*PRIVATE KEY|PGP PRIVATE KEY BLOCK)-----|\Z)")
# "tokens" and "token_count" are counts, not secrets ("max_tokens": 4096 stays readable).
_WORDS = (r"api[_-]?key|secret|token(?!s|iz|_count|_limit|_budget|_cap|_usage|_ids?\b)|"
          r"password|passwd|passphrase|pwd|credential|private[_-]?key|access[_-]?key|bearer|"
          # "pass" as a whole part of a name: db_pass, netrc_pass, PASS (not bypass, passed)
          r"(?<![A-Za-z])pass(?![A-Za-z])")
_NAME = rf"[A-Za-z0-9_.\-$:]*(?:{_WORDS})[A-Za-z0-9_.\-]*"
# "name": "value", 'name' = 'value', name: value (JSON, YAML, TOML, INI, .properties)
_PAIR_ANY = re.compile(rf"(?i)((?<![A-Za-z0-9])[\"']?{_NAME}[\"']?\s*[:=]\s*)([\"']?)"
                       r"([^\s\"',;}\]]{5,})")
# In source code only a quoted literal is masked: `tokens = tokenizer.encode(text)` stays.
_PAIR_QUOTED = re.compile(rf"(?i)((?<![A-Za-z0-9])[\"']?{_NAME}[\"']?\s*[:=]\s*)([\"'])"
                          r"([^\s\"']{8,})(?=[\"'])")
# name value with only a blank between: netrc lines (`password hunter2`), and
# `setx BINANCE_SECRET 9f8e...` (there the value must hold a digit: "secret sauce" stays).
_PAIR_BLANK_PW = re.compile(r"(?i)((?<![A-Za-z0-9])[A-Za-z0-9_.\-]*(?:passw(?:or)?d|passphrase|pwd)"
                            r"[A-Za-z0-9_.\-]*[ \t]+)([^\s\"'=:,;]{4,})")
_PAIR_BLANK_KEY = re.compile(r"(?i)((?<![A-Za-z0-9])[A-Za-z0-9_.\-]*(?:secret|api[_-]?key|"
                             r"access[_-]?key|private[_-]?key)[A-Za-z0-9_.\-]*[ \t]+)"
                             r"((?=\S*\d)[^\s\"'=:,;]{8,})")
_URL_PASSWORD = re.compile(r"(\b[a-z][a-z0-9+.\-]{1,20}://[^\s/:@\"']{1,80}:)([^\s/@\"']{3,})(@)")
_BASIC = re.compile(r"(?i)(\bbasic\s+)([A-Za-z0-9+/=_\-]{8,})")
_UUID = r"[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12}"
# A long unbroken run of letters and digits with nothing around it to say what it is.
_OPAQUE = re.compile(r"(?<![A-Za-z0-9_\-/\\.])(?=[A-Za-z0-9_\-]*\d)(?=[A-Za-z0-9_\-]*[A-Za-z])"
                     r"[A-Za-z0-9_\-]{24,}={0,2}(?![A-Za-z0-9_\-/\\.])")
# On a line that talks about a key, shorter runs and UUIDs go too.
_SECRET_LINE = re.compile(r"(?i)\b(?:api|key|keys|secret|token|password|passphrase|credential|"
                          r"seed|mnemonic|recovery|auth)\b|api[_-]?key|passw|secret|token")
_RUN = re.compile(rf"(?<![A-Za-z0-9_\-/\\.])(?:{_UUID}|(?=[A-Za-z0-9_\-+/]*\d)"
                  r"[A-Za-z0-9_\-+/]{16,}={0,2})(?![A-Za-z0-9_\-/\\.])")
# A line that is nothing but one opaque value: a file that holds just a key.
_LONE_VALUE = re.compile(rf"(?m)^[ \t]*(?:{_UUID}|(?=[^\n]*\d)(?=[^\n]*[A-Za-z])"
                         r"[A-Za-z0-9_\-+/]{20,}={0,2})[ \t]*\r?$")
# Twelve or more short lower-case words in a row: the form of a wallet recovery phrase.
# Also with a capital first letter, numbered (1. abandon 2. ability) or one word a line.
_WORD = r"(?:\d{1,2}[.):]?[ \t]*)?[A-Za-z][a-z]{2,7}(?![A-Za-z])"
_PHRASE = re.compile(rf"(?<![A-Za-z])(?:{_WORD}[ \t,;]+){{11,23}}{_WORD}")
_PHRASE_LINES = re.compile(rf"(?m)(?:^[ \t]*{_WORD}[ \t]*\r?\n){{11,23}}^[ \t]*{_WORD}[ \t]*$")

# Programming languages only: there a secret-like NAME is usually a variable, and masking
# every value after it would make the code unreadable. Notes, scripts, markup and
# notebooks are data: a key written into them is written as plain text.
CODE_SUFFIXES = frozenset({
    ".py", ".pyi", ".js", ".jsx", ".ts", ".tsx", ".mjs", ".cjs", ".java", ".kt", ".go", ".rs",
    ".c", ".h", ".cpp", ".hpp", ".cc", ".cs", ".rb", ".php", ".swift", ".scala", ".lua", ".r",
    ".jl", ".m", ".pine", ".css", ".vue", ".svelte",
})


def _opaque(match: re.Match[str]) -> str:
    """A run of 32 or more is masked. A shorter one (24 and up) only when it reads like a
    generated value: capitals, small letters and digits together, or nothing but
    hexadecimal digits. `test_read_table_2_columns_ok` stays readable."""
    run = match.group(0).rstrip("=")
    if len(run) >= 32:
        return MASK
    mixed = any(c.isupper() for c in run) and any(c.islower() for c in run) \
        and "_" not in run and "-" not in run
    return MASK if mixed or re.fullmatch(r"[0-9a-fA-F]+", run) else match.group(0)


def mask(text: str) -> str:
    """Credential shapes and `name = value` pairs in running text."""
    for pattern in SHAPES:
        text = pattern.sub(MASK, text)
    return KEY_VALUE.sub(lambda m: f"{m[1]}{m[2]}{m[3]}{MASK}", text)


def _mask_secret_lines(text: str) -> str:
    out = []
    for line in text.split("\n"):
        if _SECRET_LINE.search(line):
            line = _RUN.sub(MASK, line)
        out.append(line)
    return "\n".join(out)


def mask_file_text(text: str, code: bool = False) -> str:
    """What `mask` does, plus the forms a secret takes in a file.

    Args:
        text: Text read from a file outside Fred's project roots, or printed by git there.
        code: The file is source code in a programming language (CODE_SUFFIXES): after a
            secret-like name only a quoted literal is masked, so the code stays readable.
            Long opaque runs, key blocks and recovery phrases are masked either way.
    """
    if not text:
        return text
    text = _KEY_BLOCK.sub(MASK, text)
    for pattern in SHAPES:
        text = pattern.sub(MASK, text)
    text = _URL_PASSWORD.sub(lambda m: f"{m[1]}{MASK}{m[3]}", text)
    text = _BASIC.sub(lambda m: f"{m[1]}{MASK}", text)
    text = _PHRASE_LINES.sub(MASK, _PHRASE.sub(MASK, text))
    if code:
        text = _PAIR_QUOTED.sub(lambda m: f"{m[1]}{m[2]}{MASK}", text)
        return _OPAQUE.sub(_opaque, text)
    text = _PAIR_ANY.sub(lambda m: f"{m[1]}{m[2]}{MASK}", text)
    text = _PAIR_BLANK_PW.sub(lambda m: f"{m[1]}{MASK}", text)
    text = _PAIR_BLANK_KEY.sub(lambda m: f"{m[1]}{MASK}", text)
    text = _mask_secret_lines(text)
    text = _LONE_VALUE.sub(MASK, text)
    return _OPAQUE.sub(_opaque, text)
