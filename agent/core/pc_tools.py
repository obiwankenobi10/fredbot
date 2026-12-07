"""Constrained PC access — the ONLY way the brain touches the machine.

Design constraints (from the approved plan, and from why built-in Bash is banned):
a shell STRING cannot be classified by the approval gate (`python -c "..."`, redirection,
chained commands all hide arbitrary behaviour), so this module never accepts one. It
exposes narrow, typed, read-only operations with:

- a path jail in two zones (below)
- an argv allowlist: fixed program + allowlisted read-only subcommands, never shell=True
- hard timeouts and output caps, so a pathological command cannot wedge or flood a waking
- symlink-resistant resolution (resolve() before the containment check)

Anything beyond this — writing files, installing, running arbitrary programs — is not
available here by design; the brain must route it through a Class B proposal.

TWO ZONES FOR READING (design decision, 2026-12-02: "he should be able to read all of the things in
my pc, especially projects"):

- OWN: the WORK tree and Fred's own folder (ALLOWED_ROOTS). As it always was.
- WIDE: the folders named in WIDE_ROOTS (the owner's projects folder and the open parts of
  ~/.claude) plus any folder the owner adds (config extra_read_roots). Read-only, with five
  things added, because these folders hold what the project tree does not:
    1. closed places inside them: dot-folders, anything under an AppData, the owner's private
       matters until he opens them (_wide_closed);
    2. secret file names, a wider list than in the own zone (_wide_secret_name);
    3. every text that comes back is masked for credential shapes (common/secret_mask.py),
       and a search runs on the masked text, so it cannot be used to spell a secret out;
    4. the conversation is marked (taint.note_private), and while the mark is set the gate
       refuses the tools that send text to an address outside the PC or put it where
       other wakings and other agents read it (approval.Gate, capabilities.carries_out):
       a private file plus an instruction planted in a page plus a web address the model
       composes is how a file's content would leave the PC;
    5. the mark follows what Fred writes: a file he writes while it is set marks whoever
       reads that file later (PRIVATE_FILES), as a memory stored under it does.
  Why named folders and not the whole disk: the adversarial audit of 2026-12-02 listed
  what a deny-list leaves open on this PC (identity documents, recovery phrases, court
  and rental files, phone backups, a second drive). No list of bad names keeps up with
  that. Each further folder is the owner's own decision, one line in his settings.
  Claude conversations stay behind their own narrow door (search_history), and WRITING is
  exactly as narrow as before.

`_safe_path` is the OWN zone only, and stays the jail for everything that is not plain
reading (the first page of a PDF that goes on a public post, the price-file checks).
Reading tools use `_read_path`, and so does every outside tool that takes a file path
(capabilities.path_rule: the book reader read any document on the PC until that day).
"""
from __future__ import annotations

import json
import os
import re
import subprocess
from collections import deque
from pathlib import Path
from typing import Any

from agent.common import paths, secret_mask
from agent.common.atomic import atomic_write_text
from agent.common.logging_setup import get_logger
from agent.core import taint

LOG = get_logger("companion.pc", "agent.log")

CREATE_NO_WINDOW = 0x08000000
COMMAND_TIMEOUT = 30
MAX_OUTPUT_CHARS = 8000
MAX_FILE_CHARS = 20000
MAX_DIR_ENTRIES = 200
# A text file up to this size is read whole and paged in memory; a larger one is read in
# pieces from the disk (a 7 GB log read whole would take the daemon down).
MAX_READ_BYTES = 25 * 1024 * 1024

# Read-only roots of the OWN zone. WORK is the owner's work (inspect, never modify); HOME is
# the companion's own tree (its code, memory, logs — self-inspection for self-improvement).
ALLOWED_ROOTS: tuple[Path, ...] = (paths.WORK_ROOT.resolve(), paths.HOME.resolve())

# The WIDE zone. False closes it: reading is then the two roots above, as before.
WIDE_READ = False
USER_HOME: Path = Path.home().resolve()
# The folder that holds the WORK folder: the owner's other projects, next to it.
PROJECTS_PARENT: Path = paths.WORK_ROOT.resolve().parent
WIDE_ROOTS: tuple[Path, ...] = (PROJECTS_PARENT, USER_HOME / ".claude")
# The only place outside the own roots where git may run. A repository's own settings can
# name programs for git to start, so git does not run in a folder that may hold someone
# else's repository (and _check_repo_config looks at the settings of every repository).
GIT_WIDE_ROOTS: tuple[Path, ...] = (PROJECTS_PARENT,)

# Never readable, even inside an allowed root: secrets, credential stores, key material.
DENIED_NAMES = {".env", ".credentials.json", "credentials.json", "config.json",
                "claude_desktop_config.json", ".claude.json"}
DENIED_SUFFIXES = {".pem", ".key", ".pfx", ".p12", ".sqlite-wal",
                   ".token"}        # state/cli.token: the local console's login (round 3)

# ---- the wide zone: closed places and secret names ------------------------------------
# Of ~/.claude only what holds no residue of sessions (transcripts, pasted text, shell
# snapshots and file copies there carry keys: 112 of 2,499 transcripts did on 2026-11-16).
OPEN_IN_CLAUDE: frozenset[str] = frozenset({"agents", "skills", "hooks", "scripts",
                                            "mcp", "agent-memory", "claude.md"})
# Of the servers' folder only their code and notes: account and token files lie beside them.
SERVER_FILE_SUFFIXES: frozenset[str] = frozenset({".py", ".md"})
# Folders of the servers' folder whose name says they hold data, not code.
SERVER_DATA_WORDS: tuple[str, ...] = ("cache", "download", "output", "upload", "tmp", "temp",
                                      "log", "data", "storage", "session", "venv",
                                      "node_modules", "site-packages")
_HOME_CLOSED: frozenset[str] = frozenset({
    "appdata", "application data", "local settings", "cookies", "nethood", "printhood",
    "recent", "sendto", "start menu", "templates"})
_SYSTEM_PARTS: frozenset[str] = frozenset({
    "$recycle.bin", "system volume information", "recovery", "config.msi",
    "$windows.~bt", "$windows.~ws", "documents and settings", "appdata"})
# The owner's private matters (rental, wedding, payments, job): closed until he says otherwise,
# as in agent/actions/session_history.py. Remove the pattern to open them.
PRIVATE_PART = re.compile(r"personal[\s_\-]*matters", re.I)

WIDE_DENIED_NAMES: frozenset[str] = frozenset({
    ".netrc", "_netrc", ".npmrc", ".pypirc", ".git-credentials", "wallet.dat", "login data",
    "cookies", "web data", "key4.db", "logins.json", "cert9.db", "credentials",
    "cookies.txt", "cookies.sqlite", "cookies.json",
    # two files in the projects folder named after services whose keys they may hold
    "exasearch.txt", "context7.txt"})
WIDE_DENIED_SUFFIXES: frozenset[str] = frozenset({".ppk", ".kdbx", ".kdb", ".jks", ".keystore",
                                                  ".ovpn", ".rdp", ".env", ".session",
                                                  ".1pif", ".1pux", ".agilekeychain",
                                                  ".psafe3", ".asc", ".gpg", ".pgp"})
_SECRET_STARTS = (".env", "id_rsa", "id_ed25519", "id_ecdsa", "id_dsa", "ntuser")
_SECRET_PARTS = ("credential", "secret", "password", "passwd", "passphrase", "apikey",
                 "privatekey", "backup_code", "backup-code", "backupcode", "recovery",
                 "bitwarden", "lastpass", "keepass", "1password", "authenticator",
                 # Turkish: password, key, identity, passport, register of persons, licence
                 "sifre", "şifre", "parola", "anahtar", "kimlik", "pasaport", "nufus", "nüfus",
                 "ehliyet")
# Whole words of a file name (split at anything that is not a letter or digit).
_SECRET_WORDS: frozenset[str] = frozenset(
    "key keys token tokens pwd recovery mnemonic seed seeds wallet passport 2fa otp pin pins "
    "login logins account accounts auth creds cred cookies cookie pass iban banka hesap "
    "hesaplar tc tckn".split())
# Programming languages: there such a word in the name is a module (`secrets_store.py`,
# `auth.ts`), and the text is masked like any other.
_NAME_CODE_SUFFIXES: frozenset[str] = secret_mask.CODE_SUFFIXES

# Files Fred wrote while a conversation held wide-zone content: reading one of them later
# marks that conversation too (otherwise his own workspace would launder the mark away).
PRIVATE_FILES: Path = paths.STATE_DIR / "private_files.json"
MAX_PRIVATE_FILES = 3000

# program -> allowed first argument (subcommand). Read-only operations only.
ALLOWED_COMMANDS: dict[str, frozenset[str]] = {
    "git": frozenset({"log", "status", "diff", "show", "branch", "ls-files", "shortlog"}),
}
# Argument patterns that would turn a read-only subcommand into something else.
DENIED_ARG_PREFIXES = ("--output", "--exec", "-c", "--upload-pack", "--receive-pack",
                       "--no-index", "--ext-diff", "--textconv", "--show-signature",
                       "--open-files-in-pager")
# Settings given to every git call, whatever the repository's own settings say: no file
# monitor program, no signature check, no colour, the usual a/ b/ names in a patch, and
# nothing that enters a submodule (its settings are another repository's).
GIT_SAFE_SETTINGS: tuple[str, ...] = (
    "-c", "core.fsmonitor=false", "-c", "log.showSignature=false", "-c", "core.quotepath=false",
    "-c", "color.ui=false", "-c", "diff.noprefix=false", "-c", "diff.mnemonicPrefix=false",
    "-c", "diff.relative=false", "-c", "diff.submodule=short", "-c", "diff.ignoreSubmodules=all",
    "-c", "submodule.recurse=false", "-c", "status.submoduleSummary=false",
    # A folder that only LOOKS like the inside of a repository (a HEAD file and a
    # commondir file pointing at any .git on the PC) is not taken for one (round 4).
    "-c", "safe.bareRepository=explicit")
# Given to every subcommand that prints file content. _filter_git_output reads the lines
# that name a file, so the form of those lines is fixed here and Fred cannot change it.
GIT_CONTENT_FORCED: tuple[str, ...] = ("--no-color", "--no-ext-diff", "--no-textconv",
                                       "--src-prefix=a/", "--dst-prefix=b/")
GIT_CONTENT_COMMANDS: frozenset[str] = frozenset({"diff", "show", "log"})

# ---- which flags Fred may give -------------------------------------------------------
# A LIST OF WHAT IS ALLOWED, not of what is refused (audit round 2, 2026-12-02): a list of
# refused flags was passed four ways in one afternoon. `--color=always`, `--src-prefix=`,
# `--dst-prefix=` and `--line-prefix=` each changed the line that names a file, the filter
# no longer recognised it, and `git show <commit> --color=always` printed a deleted .env
# from the history of the repository WORK lies in. `-S` and `-G` answer "does a file I
# may not read contain this text". A flag that is not listed is refused.
_DIFF_FLAGS: frozenset[str] = frozenset(
    "-p -u --patch -s --no-patch --stat --shortstat --numstat --name-only --name-status "
    "--summary --compact-summary -w -b --ignore-all-space --ignore-space-change "
    "--ignore-blank-lines --ignore-space-at-eol --ignore-cr-at-eol -M --find-renames "
    "--find-copies --no-renames -R --minimal --patience --histogram -W --function-context "
    "--no-color".split())
_DIFF_VALUED: frozenset[str] = frozenset(
    "--stat --unified --diff-filter --find-renames --find-copies --diff-algorithm "
    "--inter-hunk-context --abbrev".split())
_WALK_FLAGS: frozenset[str] = frozenset(
    "--oneline --abbrev-commit --no-abbrev-commit --decorate --no-decorate --merges "
    "--no-merges --first-parent --all --branches --tags --remotes --reverse --follow "
    "--date-order --topo-order --author-date-order --graph --no-walk -i "
    "--regexp-ignore-case --invert-grep --all-match -m --cc".split())
_WALK_VALUED: frozenset[str] = frozenset(
    "--max-count --skip --since --after --until --before --author --committer --grep "
    "--format --pretty --date --decorate --min-parents --max-parents".split())
GIT_FLAGS: dict[str, tuple[frozenset[str], frozenset[str]]] = {
    "log": (_DIFF_FLAGS | _WALK_FLAGS, _DIFF_VALUED | _WALK_VALUED),
    "show": (_DIFF_FLAGS | frozenset("--oneline --abbrev-commit --no-abbrev-commit --decorate "
                                     "--no-decorate -m --cc --first-parent".split()),
             _DIFF_VALUED | frozenset({"--format", "--pretty", "--date", "--decorate"})),
    "diff": (_DIFF_FLAGS | frozenset({"--cached", "--staged", "--merge-base", "--quiet",
                                      "--exit-code"}), _DIFF_VALUED),
    "status": (frozenset("--porcelain -s --short -b --branch --long -u -uno -unormal -uall "
                         "--ignored --no-renames --renames --show-stash --ahead-behind "
                         "--no-ahead-behind".split()),
               frozenset({"--porcelain", "--untracked-files", "--ignored", "--find-renames"})),
    "ls-files": (frozenset("--cached -m --modified -o --others -d --deleted -i --ignored "
                           "--exclude-standard --full-name -s --stage -t --directory "
                           "--no-empty-directory -u --unmerged -k --killed".split()),
                 frozenset({"--abbrev"})),
    "shortlog": (frozenset("-s -n -e --summary --numbered --email --all --no-merges --merges "
                           "--first-parent".split()),
                 frozenset("--since --after --until --before --author --committer --group "
                           "--max-count --format".split())),
}
# -5, -n5, -U3, -M90%: a flag with its number attached.
_NUMBER_FLAG = re.compile(r"-\d{1,6}|-n\d{1,6}|-U\d{1,4}|-M\d{1,3}%?")
# Flags whose value may come as the next argument (`-n 5`, `--since yesterday`); they are
# joined here, so that what is left over is a revision or a path and nothing else.
_SEPARATE_VALUE: frozenset[str] = frozenset(
    "-n --max-count --skip --since --after --until --before --author --committer --grep".split())
# With --graph every row starts with the drawing, a line that names a file too.
_PATCH_FLAGS: frozenset[str] = frozenset(
    "-p -u --patch -W --function-context -m --cc --stat --numstat --shortstat --summary "
    "--compact-summary --name-only --name-status".split())

# Settings of a repository that make git START A PROGRAM, read another folder as the
# working tree, or fetch from a server during a read (audit, 2026-12-02: `git diff` ran a
# clean filter named in .gitattributes, `git log --format=%G?` ran gpg.program). Fred
# cannot write a repository's settings; a downloaded archive can bring them. A repository
# that has one of these is not read with git at all.
_RISKY_CONFIG = re.compile(
    r"^(?:filter\..*\.(?:clean|smudge|process)|gpg(?:\..*)?\.program|"
    r"core\.(?:pager|sshcommand|hookspath|askpass|editor|gitproxy|worktree|"
    r"alternaterefscommand|excludesfile|attributesfile)|include(?:if)?\..*|diff\.external|"
    r"diff\.orderfile|mailmap\.(?:file|blob)|"
    r"diff\..*\.(?:command|textconv)|extensions\.partialclone|"
    r"remote\..*\.(?:promisor|uploadpack|receivepack|vcs|partialclonefilter))=", re.I)
# Where a repository's own settings come from. The rest (system, global, command) is
# The owner's installation, which names git-lfs and his credential manager.
_OWN_CONFIG_SCOPES_SKIPPED: frozenset[str] = frozenset({"system", "global", "command"})
# `git branch` only lists here. Any other argument can create, move or delete a branch.
# Device names Windows answers to in every folder (NUL is the empty file to compare with).
WINDOWS_DEVICES = frozenset({"NUL", "CON", "PRN", "AUX", "CONIN$", "CONOUT$",
                             *(f"COM{i}" for i in range(1, 10)), *(f"LPT{i}" for i in range(1, 10))})
BRANCH_LIST_FLAGS = frozenset({"--list", "-l", "-a", "--all", "-r", "--remotes", "-v", "-vv",
                               "--verbose", "--show-current", "--no-color"})
HIDDEN_SECTION = "[the changes to a file you may not read are not shown]"
_ANSI = re.compile(r"\x1b\[[0-9;?]*[ -/]*[@-~]|\x1b[@-Z\\-_]")
_COMMIT_LINE = re.compile(r"^commit [0-9a-f]{7,64}\b")
_GIT_IDS = re.compile(r"(?m)^(commit |Merge: |index |parent |tree )([0-9a-f]{7,64}(?:(?:\.\.| )[0-9a-f]{7,64})*)")
_HUNK_LINE = re.compile(r"^@@+ ")


class PcToolError(ValueError):
    """A PC operation was refused by the jail/allowlist."""


def _system_places() -> tuple[Path, ...]:
    places: list[Path] = []
    for variable, usual in (("SystemRoot", r"C:\Windows"), ("ProgramData", r"C:\ProgramData")):
        try:
            places.append(Path(os.environ.get(variable) or usual).resolve())
        except (OSError, RuntimeError):
            continue
    return tuple(places)


SYSTEM_PLACES: tuple[Path, ...] = _system_places()


def _resolve(raw: str) -> Path:
    if not raw or not str(raw).strip():
        raise PcToolError("empty path")
    text = str(raw).strip()
    # A path that starts with a slash or backslash is a network path (\\server\share), a
    # device or long form (\\.\, \\?\, \??\), or relative to "the current drive"; C:name is
    # relative to a folder Windows remembers per drive. The checks below would read each of
    # them differently from Windows.
    if text.startswith(("\\", "/")) or re.match(r"^[A-Za-z]:(?![\\/])", text):
        raise PcToolError("give a full path on a local drive (C:\\...) or one relative to "
                          "your own folder; network, device and drive-relative forms are "
                          "not readable")
    try:
        candidate = Path(text).expanduser().resolve()
    except (OSError, RuntimeError, ValueError) as e:
        raise PcToolError(f"unresolvable path: {e}") from e
    # A colon after the drive names a hidden stream of a file (key.pem:x): the name and
    # suffix checks would see "key.pem:x", Windows would open key.pem.
    if any(":" in part for part in candidate.parts[1:]):
        raise PcToolError("a colon inside a path is not permitted")
    return candidate


def _in_own_zone(candidate: Path) -> bool:
    return any(candidate == root or root in candidate.parents for root in ALLOWED_ROOTS)


# Parts of a file name that say "this file holds a login", strong enough to hold inside
# Fred's own two folders as well. (The wide zone's single words, key, token, seed,
# account, would close 483 ordinary files of WORK: key_findings.md, a model's seed
# file, token-use.md. Measured on 2026-12-03.)
_OWN_SECRET_PARTS: tuple[str, ...] = (
    "credential", "secret", "password", "passwd", "passphrase", "apikey", "api_key",
    "api-key", "privatekey", "private_key", "private-key", "backup_code", "bitwarden",
    "lastpass", "keepass", "1password", "sifre", "şifre", "parola")


def _own_secret(name: str) -> bool:
    """True when a file name inside the own zone says the file holds a secret.

    Until audit round 4 this was six exact names and five suffixes, and
    an exchange's credentials file in a project's state folder (a key, its secret and its
    passphrase) was read whole by read_file, unmasked, with no mark. Three rounds
    had looked at names in git histories and never at the files that lie there now.
    """
    low = name.lower().rstrip(". ")
    suffix = Path(low).suffix
    if low in DENIED_NAMES or low in WIDE_DENIED_NAMES:
        return True
    if suffix in DENIED_SUFFIXES or suffix in WIDE_DENIED_SUFFIXES:
        return True
    if low.startswith(_SECRET_STARTS) or any(low.startswith(d + ".") for d in DENIED_NAMES):
        return True
    if suffix in _NAME_CODE_SUFFIXES:
        return False                       # secrets_store.py is a module, read as code
    return any(part in low for part in _OWN_SECRET_PARTS)


def _own_secret_name(candidate: Path) -> bool:
    return _own_secret(candidate.name)


def _wide_secret_name(name: str) -> bool:
    """True when a file name in the wide zone says the file holds a secret."""
    low = name.lower().rstrip(". ")
    suffix = Path(low).suffix
    stem = low[:len(low) - len(suffix)] if suffix else low
    if low in DENIED_NAMES or low in WIDE_DENIED_NAMES:
        return True
    if suffix in DENIED_SUFFIXES or suffix in WIDE_DENIED_SUFFIXES:
        return True
    if low.startswith(_SECRET_STARTS) or "claude_desktop_config" in low:
        return True
    if low.startswith(".claude") and "json" in low:      # .claude.json and its backups
        return True
    if any(low.startswith(denied + ".") for denied in DENIED_NAMES):   # config.json.bak
        return True
    if suffix in _NAME_CODE_SUFFIXES:
        return False
    if any(part in stem for part in _SECRET_PARTS):
        return True
    return bool(_SECRET_WORDS & set(re.split(r"[^a-z0-9çğıöşü]+", stem)))


def _wide_roots() -> tuple[Path, ...]:
    """The folders of the wide zone: the built-in ones and those the owner added in his settings."""
    roots = list(WIDE_ROOTS)
    try:
        from agent.common import config
        for raw in config.load().extra_read_roots:
            roots.append(Path(str(raw)).expanduser().resolve())
    except Exception:  # noqa: BLE001 - an unreadable setting opens nothing
        pass
    return tuple(roots)


def _wide_closed(candidate: Path, root: Path) -> str:
    """Why a place inside the wide zone is closed; '' when it is open.

    Args:
        candidate: The resolved path.
        root: The wide root that holds it. Dot-folders and program-data folders are
            looked for BELOW that root: a folder the owner named is open as a whole, whatever
            lies above it.
    """
    below = [part.lower() for part in candidate.relative_to(root).parts]
    dots = ("dot-folders hold logins, keys, session files and a tool's own settings. "
            "Open: ~/.claude/" + ", ".join(sorted(OPEN_IN_CLAUDE))
            + ". The owner's Claude conversations: search_history")
    if any(candidate == place or place in candidate.parents for place in SYSTEM_PLACES):
        return "it is a Windows system folder"
    if any(part in _SYSTEM_PARTS for part in below):
        return "it is a Windows system folder or a folder where programs keep their data"
    if any(PRIVATE_PART.search(part) for part in below):
        return ("it belongs to the owner's private matters, which stay closed until he opens "
                "them himself")
    home, users = USER_HOME, USER_HOME.parent
    in_home = candidate == home or home in candidate.parents
    if not in_home and users in candidate.parents \
            and candidate.relative_to(users).parts[0].lower() != "public":
        return "it is another user's folder"
    if root == home / ".claude":
        if below and below[0] not in OPEN_IN_CLAUDE:
            return dots
        if below[:1] == ["mcp"] and any(
                word in part for part in below[1:] for word in SERVER_DATA_WORDS):
            # ~/.claude/mcp/book-reader-cache held 99 converted documents as .md,
            # 18 of them from the owner's private matters (audit round 2).
            return ("it is where a server keeps what it worked on (converted documents, "
                    "downloads, logs), not its code")
        if (below[:1] == ["mcp"] and candidate.is_file()
                and candidate.suffix.lower() not in SERVER_FILE_SUFFIXES):
            return ("of the servers' folder only code and notes are readable ("
                    + ", ".join(sorted(SERVER_FILE_SUFFIXES)) + "): account and token files "
                    "lie beside them")
        return dots if any(part.startswith(".") for part in below[1:]) else ""
    if in_home and (root == home or root in home.parents):
        first = candidate.relative_to(home).parts[:1]
        if first and (first[0].lower() in _HOME_CLOSED or first[0].lower().startswith("ntuser")):
            return "programs keep their logins and settings there"
    if any(part.startswith(".") for part in below):
        return dots
    return ""


def reach_text() -> str:
    """Where Fred may read, in words, for the descriptions of his file tools. Built from
    the switch and the list of folders as they are when he starts: a description that
    promised more than the code allows made him promise it to the owner."""
    own = "your two project folders (the WORK tree and your own folder)"
    if not WIDE_READ:
        return (f"You can read {own}. The rest of the PC is not open to you; if the owner "
                "asks for a file elsewhere, say so plainly.")
    more = ", ".join(str(root) for root in _wide_roots())
    return (f"You can read {own}, and outside them: {more}. Closed inside those: "
            "dot-folders (of ~/.claude only agents, skills, hooks, scripts, agent-memory "
            "and the servers' code are open), folders where programs keep data, files whose "
            "name says they hold a secret, and the owner's private matters. Another folder "
            "opens when the owner adds it to his setting extra_read_roots: tell him which "
            "folder and what for. A refusal says which rule it is.")


def _private_list() -> list[str]:
    try:
        data = json.loads(PRIVATE_FILES.read_text(encoding="utf-8"))
        return [str(p) for p in data] if isinstance(data, list) else []
    except (OSError, ValueError):
        return []


def _private_files() -> set[str]:
    return set(_private_list())


def _own_store(place: Path) -> bool:
    """True for Fred's own state and log folders: his database, its copies, the day's
    chat session, the logs. Whatever a waking wrote under the mark is in there."""
    for folder in (paths.STATE_DIR, paths.LOGS_DIR):
        try:
            root = folder.resolve()
        except OSError:
            continue
        if place == root or root in place.parents:
            return True
    return False


ALL_OF_WORKSPACE = "*"      # in the list: it grew too long to name files one by one


def _in_workspace(place: Path) -> bool:
    try:
        root = paths.WORKSPACE_DIR.resolve()
    except OSError:
        return False
    return place == root or root in place.parents


def _carries_mark(place: Path) -> bool:
    """True when showing what is IN this own-zone place puts the mark on the conversation:
    a file Fred wrote under the mark, or one of his own stores once any waking has held
    the mark (the stores can be read raw, past every label: audit round 3)."""
    listed = _private_files()
    return (str(place).lower() in listed
            or (ALL_OF_WORKSPACE in listed and _in_workspace(place))
            or (_own_store(place) and taint.ever_private()))


def _remember_private(target: Path) -> None:
    """Fred wrote this file while his conversation held wide-zone content."""
    try:
        # the newest last, and the oldest dropped first (sorted by name until round 3:
        # enough later-sorting files pushed an early one off the list)
        # Nothing is ever dropped from the list (round 4: 3,000 small writes pushed the
        # one private file off it in 18 seconds). When it is full, the whole workspace
        # counts as written under the mark from then on.
        name = str(target).lower()
        known = [p for p in _private_list() if p != name] + [name]
        if len(known) > MAX_PRIVATE_FILES or ALL_OF_WORKSPACE in known:
            known = [p for p in known if p != ALL_OF_WORKSPACE][:MAX_PRIVATE_FILES]
            known.append(ALL_OF_WORKSPACE)
        PRIVATE_FILES.parent.mkdir(parents=True, exist_ok=True)
        atomic_write_text(PRIVATE_FILES, json.dumps(known, indent=0))
    except OSError as e:
        LOG.warning("could not record a file written after private reading: %s", e)


def _safe_path(raw: str) -> Path:
    """Resolve a path and enforce the OWN zone: the two project roots. Raises PcToolError.

    The jail for everything that is not plain reading. Reading tools use _read_path.
    """
    candidate = _resolve(raw)
    if not _in_own_zone(candidate):
        raise PcToolError(
            f"path is outside the allowed roots (allowed: {', '.join(str(r) for r in ALLOWED_ROOTS)})")
    if _own_secret_name(candidate):
        raise PcToolError(f"'{candidate.name}' is a protected/secret-bearing file — refused")
    return candidate


def _read_path(raw: str, content: bool = True) -> tuple[Path, bool]:
    """Resolve a path for READING. Returns (path, wide): wide is True outside the two
    project roots, and the caller then masks what it returns (secret_mask).

    Args:
        raw: The path as Fred gave it.
        content: The call returns what is IN a file (not only names). In the wide zone, and
            for a file Fred wrote after wide-zone reading, that marks the conversation,
            here, so no reader can forget it.

    Raises:
        PcToolError: The place is closed or the name says the file holds a secret.
    """
    candidate = _resolve(raw)
    if any(part.lower() == ".git" for part in candidate.parts):
        # a repository's own folder: its settings can hold a login inside an address, and
        # its objects are every version of every file. git is asked instead (run_command).
        raise PcToolError("a repository's .git folder is not read as files; ask git "
                          "(run_command: log, show, diff, status)")
    if _in_own_zone(candidate):
        if _own_secret_name(candidate):
            raise PcToolError(f"'{candidate.name}' is a protected/secret-bearing file — refused")
        if content and _carries_mark(candidate):
            taint.note_private()
        return candidate, False
    roots = _wide_roots() if WIDE_READ else ()
    holding = sorted((r for r in roots if candidate == r or r in candidate.parents),
                     key=lambda r: len(r.parts))
    if not holding:
        if not WIDE_READ:
            raise PcToolError("path is outside the allowed roots (allowed: "
                              f"{', '.join(str(r) for r in ALLOWED_ROOTS)})")
        raise PcToolError(
            f"'{candidate}' is outside the folders you may read ("
            + ", ".join(str(r) for r in (*ALLOWED_ROOTS, *roots))
            + "). The owner can open another folder for you (his setting extra_read_roots): "
              "tell him which folder and what for")
    if not re.fullmatch(r"[A-Za-z]:", candidate.drive):
        raise PcToolError("only folders on a local drive are readable")
    closed = _wide_closed(candidate, holding[-1])      # the most specific root
    if closed:
        raise PcToolError(f"'{candidate}' is closed to you: {closed}")
    if _wide_secret_name(candidate.name):
        raise PcToolError(f"'{candidate.name}' is a protected/secret-bearing file — refused")
    if content:
        taint.note_private()
    return candidate, True


def masked(text: str, target: Path, wide: bool) -> str:
    """Text from the wide zone with credential shapes masked; own-zone text unchanged."""
    if not wide:
        return text
    return secret_mask.mask_file_text(
        text, code=target.suffix.lower() in secret_mask.CODE_SUFFIXES)


def _text_encoding(target: Path) -> str:
    """The encoding to read a text file with. Raises PcToolError for a file that is not text."""
    try:
        with target.open("rb") as fh:
            head = fh.read(4096)
    except OSError as e:
        raise PcToolError(f"unreadable: {e}") from e
    if head.startswith((b"\xff\xfe", b"\xfe\xff")):
        return "utf-16"
    if b"\x00" in head:
        raise PcToolError(
            f"'{target.name}' is not a text file. Use read_table for .parquet, .csv, .xlsx "
            "and .sqlite, read_document for .pdf, .docx and .pptx, view_image for a picture, "
            "the book reader for a book")
    return "utf-8-sig"


def list_dir(raw_path: str) -> str:
    """List a directory (names, types, sizes)."""
    target, _wide = _read_path(raw_path, content=False)
    if not target.is_dir():
        raise PcToolError(f"not a directory: {target}")
    lines: list[str] = []
    try:
        entries = sorted(target.iterdir(), key=lambda p: (p.is_file(), p.name.lower()))
    except OSError as e:
        raise PcToolError(f"unreadable: {e}") from e
    for i, entry in enumerate(entries):
        if i >= MAX_DIR_ENTRIES:
            lines.append(f"… ({len(entries) - MAX_DIR_ENTRIES} more entries)")
            break
        if entry.is_dir():
            lines.append(f"[dir]  {entry.name}/")
        else:
            try:
                size = entry.stat().st_size
            except OSError:
                size = -1
            lines.append(f"[file] {entry.name}  ({size} bytes)")
    return "\n".join(lines) or "(empty directory)"


def _read_big(target: Path, encoding: str, start: int) -> str:
    """One page of a file too large to hold in memory, read from the disk in pieces. A
    line longer than a page counts as several lines here."""
    out: list[str] = []
    used = n = 0
    try:
        with target.open("r", encoding=encoding, errors="replace") as fh:
            while True:
                piece = fh.readline(MAX_FILE_CHARS)
                if not piece:
                    break
                n += 1
                if n < start:
                    continue
                if out and used + len(piece) > MAX_FILE_CHARS:
                    return "".join(out) + (f"… [truncated at {MAX_FILE_CHARS} chars — "
                                           f"continue with start_line={n}]")
                out.append(piece)
                used += len(piece)
    except OSError as e:
        raise PcToolError(f"unreadable: {e}") from e
    if not out:
        return f"(the file has only {n} lines)" if n else "(empty file)"
    return "".join(out)


def read_file(raw_path: str, start_line: int = 1) -> str:
    """Read a text file from start_line on, in pages of MAX_FILE_CHARS.

    Without paging the end of every long file was unreachable (runtime.py is past the
    cap), and Fred cannot change code it cannot read.
    """
    target, wide = _read_path(raw_path)
    if not target.is_file():
        raise PcToolError(f"not a file: {target}")
    encoding = _text_encoding(target)
    start = max(1, int(start_line or 1))
    try:
        size = target.stat().st_size
    except OSError as e:
        raise PcToolError(f"unreadable: {e}") from e
    if size > MAX_READ_BYTES:
        return masked(_read_big(target, encoding, start), target, wide)
    try:
        text = target.read_text(encoding=encoding, errors="replace")
    except OSError as e:
        raise PcToolError(f"unreadable: {e}") from e
    if start > 1:
        lines = text.splitlines(keepends=True)
        if start > len(lines):
            return f"(the file has only {len(lines)} lines)"
        text = "".join(lines[start - 1:])
    if len(text) > MAX_FILE_CHARS:
        page = text[:MAX_FILE_CHARS]
        if "\n" not in page:
            return masked(page, target, wide) + (f"\n… [truncated at {MAX_FILE_CHARS} chars "
                                                 "inside one long line]")
        page = page[:page.rfind("\n") + 1]
        return masked(page, target, wide) + (
            f"… [truncated at {MAX_FILE_CHARS} chars — continue with "
            f"start_line={start + page.count(chr(10))}]")
    return masked(text, target, wide) or "(empty file)"


def _search_big(target: Path, encoding: str, needle: str, context_lines: int,
                max_matches: int, wide: bool) -> tuple[list[str], int]:
    """search_file for a file too large to hold in memory. Returns (lines out, lines read)."""
    before: deque[tuple[int, str]] = deque(maxlen=max(0, context_lines))
    out: list[str] = []
    hits = after = n = 0
    try:
        with target.open("r", encoding=encoding, errors="replace") as fh:
            while True:
                piece = fh.readline(2000)
                if not piece:
                    break
                n += 1
                text = masked(piece.rstrip("\r\n"), target, wide)
                if needle in text.lower():
                    hits += 1
                    if hits > max_matches:
                        out.append(f"… (more matches beyond {max_matches}; narrow the query)")
                        break
                    out.append(f"--- line {n} ---")
                    out += [f"{m}: {t[:300]}" for m, t in before]
                    out.append(f"{n}: {text[:300]}")
                    before.clear()
                    after = context_lines
                elif after > 0:
                    out.append(f"{n}: {text[:300]}")
                    after -= 1
                else:
                    before.append((n, text))
    except OSError as e:
        raise PcToolError(f"unreadable: {e}") from e
    return out, n


def search_file(raw_path: str, query: str, context_lines: int = 2,
                max_matches: int = 12) -> str:
    """Find `query` inside a file and return only matching regions with line numbers.

    This is the token-efficient way to read a LONG file: locate first, then read the part
    that matters. read_file truncates blindly at a character cap, so on a big document it
    can silently miss everything past the cap — search first, then read around the hit.

    Outside the two project roots the search runs on the MASKED text: a search that could
    see what the mask hides would spell a key out one character at a time (audit,
    2026-12-02: 1,160 calls rebuilt a masked key).
    """
    target, wide = _read_path(raw_path)
    if not target.is_file():
        raise PcToolError(f"not a file: {target}")
    needle = (query or "").strip().lower()
    if not needle:
        raise PcToolError("empty query")
    encoding = _text_encoding(target)
    try:
        size = target.stat().st_size
    except OSError as e:
        raise PcToolError(f"unreadable: {e}") from e
    if size > MAX_READ_BYTES:
        out, count = _search_big(target, encoding, needle, context_lines, max_matches, wide)
        if not out:
            return f"no matches for {query!r} in {target.name} ({count} lines)"
        return "\n".join(out)[:MAX_OUTPUT_CHARS]
    try:
        text = target.read_text(encoding=encoding, errors="replace")
    except OSError as e:
        raise PcToolError(f"unreadable: {e}") from e
    lines = masked(text, target, wide).splitlines()
    out = []
    hits = 0
    for i, line in enumerate(lines):
        if needle in line.lower():
            hits += 1
            if hits > max_matches:
                out.append(f"… (more matches beyond {max_matches}; narrow the query)")
                break
            lo, hi = max(0, i - context_lines), min(len(lines), i + context_lines + 1)
            out.append(f"--- line {i + 1} ---")
            out += [f"{n + 1}: {lines[n][:300]}" for n in range(lo, hi)]
    if not out:
        return f"no matches for {query!r} in {target.name} ({len(lines)} lines)"
    return "\n".join(out)[:MAX_OUTPUT_CHARS]


# ------------------------------------------------------------------------------ git
# How the git reader is built (rewritten after audit round 2, 2026-12-02):
#   1. Flags come from a list of allowed ones (GIT_FLAGS). Everything else is refused.
#   2. What is left is sorted by asking git what each argument IS: a commit, a file of a
#      revision, or a path. A file is only accepted as revision:path, and its path is
#      checked like one Fred asked read_file for. An object id of a file or folder is
#      refused: it has no name to check.
#   3. Git itself is told what to leave out: the secret names, and, where the repository
#      is larger than what Fred may read, everything outside his folders (_scope).
#   4. The form of the output is fixed (GIT_CONTENT_FORCED, GIT_SAFE_SETTINGS), and the
#      filter reads it once more: a file in a closed place is replaced by one line, and
#      text that follows no line naming a file is hidden.
# Each of the four would have stopped the finding alone.
def _git(args: list[str], workdir: Path, timeout: int = 10) -> subprocess.CompletedProcess[str]:
    return subprocess.run(  # noqa: S603 - fixed program, no shell
        ["git", *GIT_SAFE_SETTINGS, *args], cwd=str(workdir), capture_output=True, text=True,
        encoding="utf-8", errors="replace", timeout=timeout, stdin=subprocess.DEVNULL,
        creationflags=CREATE_NO_WINDOW,
        # no GIT_DIR, GIT_WORK_TREE or GIT_CONFIG_* handed down from whoever started Fred
        env={**{k: v for k, v in os.environ.items() if not k.upper().startswith("GIT_")},
             "GIT_OPTIONAL_LOCKS": "0", "GIT_NO_LAZY_FETCH": "1", "GIT_TERMINAL_PROMPT": "0"})


def _git_top(workdir: Path) -> Path | None:
    """The top folder of the repository `workdir` is in, or None when it is in none."""
    try:
        proc = _git(["rev-parse", "--show-toplevel"], workdir)
    except (subprocess.TimeoutExpired, OSError):
        return None
    top = proc.stdout.strip()
    return Path(top).resolve() if proc.returncode == 0 and top else None


def _check_repo_layout(top: Path | None, workdir: Path) -> None:
    """Git is used only where a folder's history lies in its own .git folder.

    Everything else in this reader measures what Fred may see by the folder git reports
    as the top of the repository. That holds only when the history belongs to that folder.
    Audit round 3: a linked worktree (.git is a FILE that points into another repository)
    lies inside WORK, its top is in the own zone, and its history is the whole MAIN
    PROJECTS repository: `git show <commit>` there printed files from outside WORK,
    unmasked, with no mark. Claude Code makes such worktrees all the time. A planted
    folder with a .git file did the same for any repository on the PC.
    """
    if top is None:
        return
    dot = top / ".git"
    problem = ""
    if not dot.is_dir():
        problem = ("its .git is a file that points into another repository (a linked "
                   "worktree or a submodule)")
    elif (dot / "commondir").exists() or (dot / "objects" / "info" / "alternates").exists():
        problem = "it borrows its history from another repository"
    else:
        for flag in ("--absolute-git-dir", "--git-common-dir"):
            try:
                said = _git(["rev-parse", flag], workdir).stdout.strip()
                same = bool(said) and (workdir / said).resolve() == dot.resolve()
            except (subprocess.TimeoutExpired, OSError, RuntimeError, ValueError):
                same = False
            if not same:
                problem = "git reads its history from another place than this folder's own .git"
                break
    if problem:
        raise PcToolError(f"git is not used in this folder: {problem}, and that history "
                          "holds files from outside what you may read. Read the files here "
                          "with read_file and list_dir.")


def _check_repo_config(workdir: Path) -> None:
    """Refuse a repository whose own settings would make git start a program.

    Every setting is read with the place it comes from (`--show-scope -z`), so the
    repository's own file, a per-worktree file and anything they include are all seen,
    and a value with a line break in it cannot pass for a second setting.
    """
    try:
        listed = _git(["config", "--list", "--show-scope", "-z"], workdir).stdout
    except (subprocess.TimeoutExpired, OSError) as e:
        raise PcToolError(f"could not read the repository's settings: {e}") from e
    fields = listed.split("\0")
    for scope, entry in zip(fields[0::2], fields[1::2]):
        if scope.strip().lower() in _OWN_CONFIG_SCOPES_SKIPPED:
            continue
        key = entry.split("\n", 1)[0].strip()
        if _RISKY_CONFIG.match(key + "="):
            raise PcToolError(
                f"this repository's own settings name a program for git to start "
                f"('{key[:60]}'), so git is not used on it. Read its files with read_file "
                "instead")


def _verdict(place: Path) -> str:
    """'own', 'wide' or 'closed' for a path a git command names or prints."""
    try:
        _path, wide = _read_path(str(place), content=False)
    except PcToolError:
        return "closed"
    return "wide" if wide else "own"


def _git_flag_allowed(sub: str, flag: str) -> bool:
    exact, valued = GIT_FLAGS[sub]
    if flag in exact or _NUMBER_FLAG.fullmatch(flag):
        return True
    name, equals, _value = flag.partition("=")
    return bool(equals) and name in valued


def _git_kind(spec: str, workdir: Path) -> str:
    """What git says an argument is: 'commit', 'tag', 'tree', 'blob', or '' (no one object)."""
    try:
        proc = _git(["cat-file", "-t", spec], workdir)
    except (subprocess.TimeoutExpired, OSError):
        return ""
    return proc.stdout.strip() if proc.returncode == 0 else ""


def _is_commit(spec: str, workdir: Path) -> bool:
    try:
        proc = _git(["rev-parse", "--verify", "--quiet", "--end-of-options",
                     spec + "^{commit}"], workdir)
    except (subprocess.TimeoutExpired, OSError):
        return False
    return proc.returncode == 0


def _split_rev_path(spec: str) -> tuple[str, str] | None:
    """(revision, path) of a revision:path argument, split where git splits it: at the
    first colon outside braces (`HEAD@{2026-01-01 10:00:00}:a.txt`). None without one."""
    depth = 0
    for i, ch in enumerate(spec):
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth = max(0, depth - 1)
        elif ch == ":" and depth == 0:
            return spec[:i], spec[i + 1:]
    return None


def _range_parts(spec: str) -> list[str] | None:
    """The revisions in `A..B`, `A...B`, `^A`, `A^@`, `A^!`; None for an empty argument."""
    body = spec[1:] if spec.startswith("^") else spec
    body = re.sub(r"\^(?:@|!|-\d*)$", "", body)
    for sep in ("...", ".."):
        if sep in body:
            left, _, right = body.partition(sep)
            return [left or "HEAD", right or "HEAD"]
    return [body] if body else None


def _refuse_secret_name(name: str, workdir: Path) -> None:
    if name and (_own_secret(name) or (not _in_own_zone(workdir) and _wide_secret_name(name))):
        raise PcToolError(f"'{name}' is a protected/secret-bearing file — refused")


def _marks(place: Path, kind: str) -> bool:
    """True when showing this place puts the mark on the conversation."""
    return kind == "wide" or _carries_mark(place)


def _check_named_file(spec: str, path: str, workdir: Path, top: Path | None) -> bool:
    """A file or folder of a revision (revision:path): the path is checked like one Fred
    asked read_file for. Returns True when it marks the conversation."""
    _refuse_secret_name(re.split(r"[\\/]", path)[-1], workdir)
    relative = path.startswith(("./", "../", ".\\", "..\\"))
    try:
        place = ((workdir if relative or top is None else top) / path).resolve()
    except (OSError, RuntimeError, ValueError) as e:
        raise PcToolError(f"argument '{spec}' is not permitted") from e
    kind = _verdict(place)
    if kind == "closed":
        raise PcToolError(f"argument '{spec}' names a place you may not read")
    return _marks(place, kind)


def _check_git_path(a: str, workdir: Path, top: Path | None, sub: str) -> bool:
    """A path argument. Returns True when it marks the conversation."""
    if a.startswith(":"):
        raise PcToolError(f"argument '{a}' is not permitted (pathspec magic)")
    _refuse_secret_name(re.split(r"[\\/]", a)[-1], workdir)
    wild = re.search(r"[*?\[]", a)
    fixed = a
    if wild and ".." in re.split(r"[\\/]", a):
        # git works `..` out AFTER the pattern: `x*/../../OTHER` named a folder two levels
        # up while the part before the wildcard was the folder git ran in (round 3)
        raise PcToolError(f"argument '{a}' is not permitted: a pattern may not climb with '..'")
    if wild:      # a pattern: the folder above its first wildcard decides
        fixed = a[:max(a.rfind("/", 0, wild.start()), a.rfind("\\", 0, wild.start())) + 1]
    if Path(fixed.rstrip("\\/") or ".").name.split(".")[0].upper() in WINDOWS_DEVICES:
        raise PcToolError(f"argument '{a}' is not permitted")
    try:
        place = (workdir / fixed).resolve() if fixed else workdir      # absolute replaces workdir
    except (OSError, RuntimeError, ValueError) as e:
        raise PcToolError(f"argument '{a}' is not permitted") from e
    kind = _verdict(place)
    if kind == "closed":
        raise PcToolError(f"argument '{a}' names a place you may not read")
    if sub == "diff" and top is not None and place != top and top not in place.parents:
        # with a path outside the repository `git diff` compares any two files on disk
        raise PcToolError(f"argument '{a}' points outside the repository; 'git diff' shows "
                          "changes inside it only")
    return _marks(place, kind)


def _scope(top: Path | None) -> list[str] | None:
    """The pathspecs that keep git inside Fred's folders, where the repository is larger
    than what he may read (the WORK folder may lie inside a larger repository). None when the
    whole repository lies in a place he may read."""
    if top is None or _in_own_zone(top):
        return None
    if WIDE_READ and _verdict(top) == "wide":
        return None
    return [f":(top,literal){root.relative_to(top).as_posix()}"
            for root in ALLOWED_ROOTS if top in root.parents]


def _secret_excludes() -> list[str]:
    """Pathspecs that make git itself leave the secret names out of what it prints."""
    return ([f":(exclude,top,icase,glob)**/{name}" for name in sorted(DENIED_NAMES)]
            + [f":(exclude,top,icase,glob)**/*{suffix}" for suffix in sorted(DENIED_SUFFIXES)])


def _plan_git(args: list[str], workdir: Path, top: Path | None) -> tuple[list[str], bool, bool]:
    """Check a git command and build the one that runs.

    WHY the checks (2026-12-02): `git diff` compares any two files on disk when one of them
    lies outside the repository, with or without --no-index (the Gemini review: `git diff
    NUL <file>` printed a Windows file from inside the jail). `git branch -D` reached git.
    A file named by its revision outside the folder git was started in, or by its object
    id, was printed without its name being looked at. Round 2: flags that change how git
    writes the line naming a file blinded the filter, and `git diff <id> <id>` printed any
    two files.

    Args:
        args: The subcommand and Fred's arguments.
        workdir: The folder the command runs in (already inside the jail).
        top: The top folder of the repository, or None outside one.

    Returns:
        (the arguments git runs with, an argument marks the conversation, the output is
        plain text or names and has no patch for the filter to read)

    Raises:
        PcToolError: An argument is refused.
    """
    sub = args[0]
    if sub == "branch":
        extra = [a for a in args[1:] if a not in BRANCH_LIST_FLAGS]
        if extra:
            raise PcToolError(f"'git branch' only lists branches here; '{extra[0]}' is not "
                              f"permitted (allowed: {', '.join(sorted(BRANCH_LIST_FLAGS))})")
        return list(args), False, True
    if sub == "diff" and top is None:
        raise PcToolError("'git diff' works only inside a git repository; use read_file to "
                          "read a file")
    flags: list[str] = []
    loose: list[str] = []          # before `--`: revisions, files of a revision, or paths
    paths_given: list[str] = []    # after `--`
    rest, i, after_dashes = list(args[1:]), 0, False
    while i < len(rest):
        a = rest[i]
        i += 1
        if "%G" in a:
            raise PcToolError("signature placeholders (%G...) are not permitted")
        if after_dashes:
            paths_given.append(a)
        elif a == "--":
            after_dashes = True
        elif a.startswith("-") and a != "-":
            if a in _SEPARATE_VALUE and i < len(rest) and not (sub == "shortlog" and a == "-n"):
                a, i = (f"-n{rest[i]}" if a == "-n" else f"{a}={rest[i]}"), i + 1
            if not _git_flag_allowed(sub, a):
                allowed = sorted(GIT_FLAGS[sub][0] | {f"{v}=…" for v in GIT_FLAGS[sub][1]})
                raise PcToolError(
                    f"the flag '{a.split('=', 1)[0]}' is not on the list for 'git {sub}' "
                    f"(allowed: {' '.join(allowed)}; a number as -5, -n5, -U3)")
            flags.append(a)
        else:
            loose.append(a)
    if "--graph" in flags:
        shown = [f for f in flags if f in _PATCH_FLAGS or f.startswith(("-U", "--unified",
                                                                        "--stat="))]
        if shown:
            raise PcToolError(f"--graph is for a list of commits only; leave out {shown[0]}")
        flags.append("--no-patch")

    revs: list[str] = []
    files: list[str] = []
    wide = False
    for a in loose:
        if sub in ("status", "ls-files") or top is None:
            paths_given.append(a)
            continue
        if a.startswith(":") and not re.match(r":(?:[0-3]:)?[^:(!^/]", a):
            raise PcToolError(f"argument '{a}' is not permitted (pathspec magic, or a search "
                              "of commit messages: use --grep=...)")
        kind = _git_kind(a, workdir)
        if kind == "commit" or (kind == "tag" and _is_commit(a, workdir)):
            revs.append(a)
        elif kind in ("blob", "tree", "tag"):
            split = _split_rev_path(a)
            if split is None or kind == "tag":
                raise PcToolError("name a file as revision:path (HEAD:folder/file), not by "
                                  "its object id")
            if sub != "show" and (kind == "tree" or sub != "diff"):
                raise PcToolError(
                    f"'{a}' names a {'folder' if kind == 'tree' else 'file'} of a revision. "
                    "Read it with 'git show revision:path'; compare with 'git diff <rev1> "
                    "<rev2> -- <path>'")
            path = split[1]
            if not split[0] and re.match(r"[0-3]:", path):       # :2:path, a stage of the index
                path = path[2:]
            wide = _check_named_file(a, path, workdir, top) or wide
            files.append(a)
        else:
            parts = _range_parts(a)
            if parts and all(_is_commit(p, workdir) for p in parts):
                revs.append(a)
            else:
                paths_given.append(a)
    for a in paths_given:
        wide = _check_git_path(a, workdir, top, sub) or wide

    scope = _scope(top)
    if scope is not None and not scope:
        raise PcToolError("this repository holds none of the folders you may read")
    if sub == "ls-files":
        return [sub, *flags, "--", *paths_given], wide, True
    if sub == "status":
        return ([sub, "--ignore-submodules=all", *flags, "--", *(paths_given or scope or [])],
                wide, True)
    if sub == "shortlog":
        return [sub, *flags, *(revs or ["HEAD"]), "--", *(paths_given or scope or [])], wide, True
    if files:
        if revs or paths_given or (sub == "diff" and len(files) != 2):
            raise PcToolError(
                "give either files of a revision (revision:path; 'git diff' takes exactly "
                "two) or revisions and paths, not both in one call")
        return [sub, *GIT_CONTENT_FORCED, *flags, *files], wide, True
    if top is None:
        return [sub, *GIT_CONTENT_FORCED, *flags, "--", *paths_given], wide, False
    pathspecs = list(paths_given or scope or [":/"])
    if "--follow" not in flags:               # --follow takes exactly one path
        pathspecs += _secret_excludes()
    extra = ["--ignore-submodules=all"] if sub == "diff" else []
    return [sub, *GIT_CONTENT_FORCED, *extra, *flags, *revs, "--", *pathspecs], wide, False


def _header_names(line: str) -> list[str] | None:
    """The file names in a line that opens a file's part of a patch; None when the line is
    not one this code can read (a quoted name, a form it does not know)."""
    for start in ("diff --cc ", "diff --combined "):
        if line.startswith(start):
            return [line[len(start):]]
    if not line.startswith("diff --git a/"):
        return None
    rest = line[len("diff --git "):]
    half = (len(rest) - 1) // 2
    if len(rest) % 2 and rest[half] == " " and rest[half + 1:half + 3] == "b/" \
            and rest[2:half] == rest[half + 3:]:
        return [rest[2:half]]                 # the usual form: a/NAME b/NAME
    names: list[str] = []                     # a rename or copy: every way to split it
    for cut in re.finditer(r" b/", rest):
        names += [rest[2:cut.start()], rest[cut.end():]]
    return names or None


def _filter_git_output(out: str, top: Path | None, plain: bool = False) -> tuple[str, bool]:
    """Take out of git's answer what Fred may not read. Returns (text, held wide content).

    A repository can be larger than the folder git was started in, and `log -p` or
    `show <commit>` print every file a commit touched. So each printed file is checked
    like a path Fred asked for: the part of a file in a closed place or with a secret
    name is replaced by one line. Text of a patch that follows no line naming a file is
    hidden too (the form of the output is fixed in _plan_git; this is for the case where
    it is not what this code expects). Lines that name the owner's private folders are dropped.

    Args:
        out: What git printed.
        top: The top folder of the repository.
        plain: The output is a file's text or a list of names (`show revision:path`,
            `status`): there is no patch in it to read, only the private names to drop.
    """
    out = _ANSI.sub("", out)
    kept: list[str] = []
    wide = hiding = in_file = False
    dropped = 0
    for line in out.split("\n"):
        if not plain and top is not None:
            if line.startswith("diff --"):
                names = _header_names(line) or []
                kinds = []
                for name in names:
                    try:
                        place = (top / name).resolve()
                    except (OSError, RuntimeError, ValueError):
                        kinds.append("closed")
                        continue
                    kinds.append(_verdict(place))
                    wide = wide or kinds[-1] == "wide" or _carries_mark(place)
                hiding = not names or "closed" in kinds
                in_file = not hiding
                if hiding:
                    kept.append(HIDDEN_SECTION)
                    continue
            elif _COMMIT_LINE.match(line):
                hiding = in_file = False
            elif not hiding and not in_file and _HUNK_LINE.match(line):
                hiding = True          # the text of a file, and no line above says which
                kept.append(HIDDEN_SECTION)
                continue
        if hiding:
            continue
        if PRIVATE_PART.search(line):
            dropped += 1
            continue
        kept.append(line)
    if dropped:
        kept.append(f"({dropped} lines that name the owner's private folders are left out)")
    return "\n".join(kept), wide


def run_command(program: str, args: list[str], cwd: str | None = None) -> str:
    """Run an allowlisted read-only command as argv (never a shell string)."""
    program = (program or "").strip().lower()
    if program not in ALLOWED_COMMANDS:
        raise PcToolError(f"'{program}' is not an allowed program "
                          f"(allowed: {', '.join(sorted(ALLOWED_COMMANDS))})")
    args = [str(a) for a in (args or [])]
    if not args:
        raise PcToolError(f"'{program}' needs a subcommand "
                          f"(allowed: {', '.join(sorted(ALLOWED_COMMANDS[program]))})")
    if args[0] not in ALLOWED_COMMANDS[program]:
        raise PcToolError(f"'{program} {args[0]}' is not allowed "
                          f"(allowed: {', '.join(sorted(ALLOWED_COMMANDS[program]))})")
    for a in args:
        low = a.lower()
        if any(low.startswith(p) for p in DENIED_ARG_PREFIXES) or "\0" in a:
            raise PcToolError(f"argument '{a}' is not permitted")
    workdir, wide = _read_path(cwd, content=False) if cwd else (paths.WORK_ROOT, False)
    if not workdir.is_dir():
        raise PcToolError(f"cwd is not a directory: {workdir}")
    if wide and not any(workdir == root or root in workdir.parents for root in GIT_WIDE_ROOTS):
        raise PcToolError("outside your project roots git runs only under the owner's projects "
                          f"folder ({', '.join(str(r) for r in GIT_WIDE_ROOTS)}); read the "
                          "files with read_file instead")
    top = _git_top(workdir)
    if top is None:
        # Every check below measures by the folder git names as the top of the working
        # tree. Where git names none (a bare repository, the inside of a .git folder, a
        # planted folder with a HEAD file) there is nothing to measure by, and until
        # round 4 git then ran unchecked: `log --all -p` printed 14 .env files of the
        # repository such a folder pointed at.
        raise PcToolError("git works only inside a git repository whose files are checked "
                          "out in this folder; use read_file and list_dir here")
    _check_repo_layout(top, workdir)
    _check_repo_config(workdir)
    argv, named_wide, plain = _plan_git(args, workdir, top)
    try:
        proc = _git(argv, workdir, timeout=COMMAND_TIMEOUT)
    except subprocess.TimeoutExpired:
        raise PcToolError(f"command timed out after {COMMAND_TIMEOUT}s") from None
    except OSError as e:
        raise PcToolError(f"could not run: {e}") from e
    out = (proc.stdout or "") + (("\n[stderr] " + proc.stderr) if (proc.stderr or "").strip()
                                 else "")
    LOG.info("pc run: %s %s (rc=%s, %d chars)", program, args[0], proc.returncode, len(out))
    out, printed_wide = _filter_git_output(out, top, plain=plain)
    if wide or named_wide or printed_wide:
        taint.note_private()
        # as data: a diff of a settings file is one. The ids git prints itself (commit,
        # index, Merge) are not secrets, and without them Fred cannot name a commit.
        ids: list[str] = []

        def keep(match: re.Match[str]) -> str:
            ids.append(match.group(2))
            return f"{match.group(1)}\x00{len(ids) - 1}\x00"
        out = _GIT_IDS.sub(keep, out)
        out = secret_mask.mask_file_text(out)
        out = re.sub(r"\x00(\d+)\x00", lambda m: ids[int(m.group(1))], out)
    if len(out) > MAX_OUTPUT_CHARS:
        out = out[:MAX_OUTPUT_CHARS] + f"\n… [truncated at {MAX_OUTPUT_CHARS} chars]"
    return out.strip() or f"(no output, exit code {proc.returncode})"


# ---------------------------------------------------------------------- writing
# Writing is deliberately much narrower than reading. Fred may read most of the owner's
# work; it may only WRITE into its own workspace and the folders the owner already
# reviews. Everything else — source, config, secrets, identity, the rest of his
# files — stays read-only, because changing those is self-modification and belongs in
# the Class B approval gate, not in a routine tool call.
MAX_WRITE_CHARS = 200_000
_TEXT_SUFFIXES = {".md", ".txt", ".json", ".yaml", ".yml", ".csv", ".log", ".py.txt"}


def _safe_write_path(raw: str) -> Path:
    """Resolve a path for WRITING and enforce the (narrow) writable jail."""
    if not raw or not str(raw).strip():
        raise PcToolError("empty path")
    raw_s = str(raw).strip()
    roots = [r.resolve() for r in paths.WRITABLE_ROOTS]
    try:
        candidate = Path(raw_s).expanduser()
        if not candidate.is_absolute():
            # A relative path like "finds/x.md" is the natural way to
            # write one, but it would resolve against the process CWD and be refused.
            # Try it against the work root and each writable root before giving up.
            for base in (paths.WORK_ROOT, paths.HOME, *roots):
                trial = (base / candidate).resolve()
                if any(trial == r or r in trial.parents for r in roots):
                    candidate = trial
                    break
            else:
                candidate = candidate.resolve()
        else:
            candidate = candidate.resolve()
    except (OSError, RuntimeError) as e:
        raise PcToolError(f"unresolvable path: {e}") from e
    if not any(candidate == r or r in candidate.parents for r in roots):
        raise PcToolError(
            "writing is only allowed in: "
            + ", ".join(str(r) for r in roots)
            + ". To change anything else (code, config, identity), propose it as a "
              "Class B change instead.")
    if candidate.name.lower() in DENIED_NAMES or candidate.suffix.lower() in DENIED_SUFFIXES:
        raise PcToolError(f"'{candidate.name}' is a protected/secret-bearing name — refused")
    if candidate.suffix.lower() not in _TEXT_SUFFIXES:
        raise PcToolError(
            f"'{candidate.suffix or 'no extension'}' is not a writable text type "
            f"(allowed: {', '.join(sorted(_TEXT_SUFFIXES))})")
    if any(part == ".git" for part in candidate.parts):
        raise PcToolError("refusing to write inside a .git directory")
    return candidate


def write_file(raw_path: str, content: str, append: bool = False) -> str:
    """Create or overwrite a text file inside the writable jail (atomic)."""
    private = taint.private()      # read once, first: what is written below is judged by it
    target = _safe_write_path(raw_path)
    workspace = paths.WORKSPACE_DIR.resolve()
    staged = workspace / "code_changes"
    if private and (target == staged or staged in target.parents):
        # Files there become a commit, a review file the owner's other agents read, and a card
        # (selfmod/code_change.py): none of them knows the mark (round 4).
        raise PcToolError(
            "in this conversation you read a file from outside your project folders; a "
            "code change is not staged from it. Keep what you learned with remember, and "
            "stage the change in a conversation that has read no such file.")
    if private and not (target == workspace or workspace in target.parents):
        # The finds folder and the reports folder are read later by the owner and by
        # wakings that have the web and do not know where a file's text came from
        # (audit round 2). The workspace keeps the mark: _remember_private.
        raise PcToolError(
            "in this conversation you read a file from outside your project folders, and "
            "what you write now may hold its content. The finds folder and the reports "
            "folder are read later without that mark, by the owner and by wakings with the web. "
            f"Write it into your workspace ({workspace}) instead: a conversation that "
            "reads it there later carries the mark. Or do this step in a conversation "
            "that has read no such file.")
    content = content if content is not None else ""
    if len(content) > MAX_WRITE_CHARS:
        raise PcToolError(f"content is {len(content)} chars (limit {MAX_WRITE_CHARS})")
    existed = target.is_file()
    if append and existed:
        content = target.read_text(encoding="utf-8-sig", errors="replace") + content
        if len(content) > MAX_WRITE_CHARS:
            raise PcToolError("appending would exceed the size limit")
    target.parent.mkdir(parents=True, exist_ok=True)
    atomic_write_text(target, content)
    if private:
        # What Fred writes now may hold what he read outside his project roots: whoever
        # reads this file later starts with the same mark (_read_path).
        _remember_private(target.resolve())
    LOG.info("pc write: %s (%d chars, %s)", target, len(content),
             "appended" if append and existed else "overwrote" if existed else "created")
    return (f"{'appended to' if append and existed else 'overwrote' if existed else 'created'} "
            f"{target} ({len(content)} chars)")
