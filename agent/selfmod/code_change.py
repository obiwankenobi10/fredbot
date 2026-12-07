"""Fred's gated path for changing its own code (Class B: the owner approves each change).

WHY: until 2026-11-08 Fred could write notes, edit GOALS and draft skills, nothing else,
so "development" could only ever mean a skill draft. A week of wakings produced eight
GOALS.md commits and no new capability. The owner granted write access, and GENESIS files
"new tool grants" under Class B. This module is the reviewable shape of that grant:

  stage    stage_code_change records exact-text edits or new files. Each edit is checked
           against master at once (it must match exactly once, and Python must still
           compile), so a bad edit fails while Fred is still looking at the code.
  propose  propose_change(kind="code_change") commits the staged files on a branch
           fred/<slug>-<stamp> in a scratch worktree and RUNS NOTHING. The owner gets a card
           in plain words (what changes, whether the new lines reach outside Fred:
           programs, network, secrets, files, approvals) with Approve / Deny buttons; the
           full diff goes to reports/code_changes/, never into the chat.
  merge    On approval the change is checked out in a scratch tree (replayed onto master if
           master moved meanwhile), the import check and the whole suite run there, and only
           a green run lands on master. Fred then restarts to load it.

Nothing Fred stages executes before the owner's approval. The first version (2026-11-08
morning) ran the suite at propose time, so Fred-written code, a new test file included,
ran with the owner's Windows rights before anyone had read it: the gate guarded the merge but
not the execution. Outside this path Fred cannot run code at all (run_command allows
read-only git subcommands only), so that was a new power, not a convenience.

History stays linear and every code commit starts with "self-change(", because that is
what the supervisor's boot watchdog reverts after three failed boots (it runs a plain
`git revert HEAD`, which cannot undo a merge commit). A change that bricks Fred is
therefore rolled back without anyone touching the protected supervisor.

Out of reach by construction: anything outside agent/ and tests/, deleting files, and
the files that define Fred's own limits (OFF_LIMITS and the golden manifest). Changing
those stays with the owner.
"""
from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import threading
import time
from pathlib import Path, PurePosixPath
from typing import Any

from agent.common import paths
from agent.common.atomic import atomic_write_text
from agent.common.logging_setup import get_logger

LOG = get_logger("companion.codechange", "agent.log")

CREATE_NO_WINDOW = 0x08000000
MAIN_BRANCH = "master"
BRANCH_PREFIX = "fred/"
MERGE_ATTEMPTS = 3   # replays when master moves during the checks (see merge)
COMMIT_PREFIX = "self-change(class=B): code — "   # the boot watchdog reverts "self-change("
_FRED = ("-c", "user.name=Fred", "-c", "user.email=fred@companion.local")
# Module attributes, read at call time, so tests can point them at a scratch repo.
REPO: Path = paths.HOME
STAGING_DIR: Path = paths.WORKSPACE_DIR / "code_changes"
REVIEW_DIR: Path = paths.REPORTS_DIR / "code_changes"
WORKTREE_DIR: Path = paths.LOCAL_APPDATA / "CompanionWorktrees"  # only Fred's own process uses it
PYTHON: Path = paths.HOME / ".venv" / "Scripts" / "python.exe"
RESTART_FILE: Path = paths.STATE_DIR / "recycle.request"  # the supervisor's restart contract

ALLOWED_TOPS = ("agent/", "tests/")
ALLOWED_SUFFIXES = frozenset({".py", ".md", ".json", ".txt"})
# The files that define Fred's limits: readable, never changeable through this path.
OFF_LIMITS = frozenset({
    "agent/core/approval.py",          # the gate and the approval broker (golden manifest)
    "agent/core/policy.py",            # waking invariants (golden manifest)
    "agent/selfmod/code_change.py",    # this path's own rules
    "agent/common/paths.py",           # the write jail's roots
    "agent/core/pc_tools.py",          # the read, write and command jails
    "agent/core/capabilities.py",      # the server deny-list (ccxt-mcp can place trades)
    "agent/common/secrets_store.py",   # credentials
    "agent/common/logging_setup.py",   # secret redaction in logs
    "agent/selfmod/skills.py",         # what lets a skill go on without the owner's approval
    "agent/selfmod/reviewer.py",       # the second reader and its exam
    "agent/selfmod/reviewer_exam.py",
    "agent/core/taint.py",             # what counts as outside content
    # Added 2026-12-02 (Gemini review P-03, the design decision): five more files that define
    # what Fred may reach, and the two that came with the wider read zone that day.
    "agent/core/read_tools.py",        # which tools on the owner's servers run without a card
    "agent/actions/tool_call.py",      # what a tool call asked for by card may touch
    "agent/core/resolvers.py",         # the measurements that settle Fred's own bets
    "agent/actions/session_history.py",  # what of the owner's conversations is readable
    "agent/common/config.py",          # the settings loader (allowance, opened servers)
    "agent/core/file_readers.py",      # the table and document readers of the read jail
    "agent/common/secret_mask.py",     # what is masked in text from outside the roots
    "tools/table_reader.py",           # hides secret columns, refuses ordering on text
    "agent/core/result_hooks.py",      # sets the mark from a tool's answer; cuts the book list
})
# Windows opens agent/core/PC_tools.py as agent/core/pc_tools.py, so names are compared
# without case (2026-12-02: an upper-case letter passed the list above).
_OFF_LIMITS_LOWER = frozenset(name.lower() for name in OFF_LIMITS)
# Every waking runs through these: allowed, but flagged on the owner's card.
CORE_FILES = frozenset({"agent/runtime.py", "agent/core/brain.py",
                        "agent/core/companion_tools.py", "agent/core/attention.py",
                        # answering the owner, what an approval carries out, the jobs: they
                        # were part of runtime.py until 2026-12-02
                        "agent/core/chat.py", "agent/core/executors.py",
                        "agent/core/jobs.py"})
MAX_FILES = 12
MAX_FILE_CHARS = 150_000
STALE_BRANCH_DAYS = 8          # a code change waits 7 days (approval.TTL_BY_KIND)
CARD_WHY_CHARS = 320
TEST_TIMEOUT = 900
SLUG_RE = re.compile(r"[a-z0-9][a-z0-9-]{2,39}")
_BRANCH_RE = re.compile(r"fred/[a-z0-9][a-z0-9-]{2,39}-\d{8}")
_SHA_RE = re.compile(r"[0-9a-f]{40}")

_lock = threading.Lock()  # one git sequence at a time: tools run in worker threads

TESTS_AFTER_CONFIRM = ("not run yet: the import check and the full suite run after "
                       "the owner approves, and only a green run merges")

# A keyword scan of the ADDED lines, for the card: what a reviewer should read first.
# It is a reading aid, not a boundary: Python can always reach these some other way.
_FLAGS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("runs programs", re.compile(r"\bsubprocess\b|\bPopen\b|\bcreate_subprocess_\w+"
                                 r"|\bos\.(?:system|startfile|exec\w*|spawn\w*)\b")),
    ("network", re.compile(r"\b(?:httpx|requests|urllib\d?|aiohttp|socket|http\.client"
                           r"|websockets?|smtplib)\b")),
    ("native Windows calls", re.compile(r"\b(?:ctypes|winreg|win32\w*|_winapi|msvcrt)\b")),
    ("secrets", re.compile(r"\b(?:keyring|secrets_store|get_secret|set_secret)\b")),
    ("dynamic code", re.compile(r"\b(?:eval|exec|__import__|importlib|pickle|marshal)\b"
                                r"|(?<!re\.)\bcompile\(")),
    ("writes or deletes files", re.compile(r"\b(?:write_text|write_bytes|atomic_write_\w+"
                                           r"|shutil|unlink|rmtree|os\.remove|os\.rename"
                                           r"|os\.replace)\b|\bopen\(")),
    ("approval wiring", re.compile(r"\b(?:Gate|allowlist|can_use_tool|broker|executors"
                                   r"|BUTTON_APPROVABLE|WRITE_TOOL_NAMES|FREE_TOOLS)\b")),
    ("messages out", re.compile(r"\b(?:send_to_owner|send_x_post|x_poster|telegram)\b")),
)


class CodeChangeError(Exception):
    """A staged edit, proposal or merge was refused; the message is written for Fred."""


# ------------------------------------------------------------------ plumbing
def _run(args: list[str], cwd: Path, timeout: int = 120,
         env: dict[str, str] | None = None) -> subprocess.CompletedProcess[str]:
    try:
        return subprocess.run(args, cwd=str(cwd), capture_output=True, text=True,
                              encoding="utf-8", errors="replace", env=env,
                              creationflags=CREATE_NO_WINDOW, timeout=timeout)
    except subprocess.TimeoutExpired as e:
        raise CodeChangeError(f"{Path(args[0]).name} timed out after {timeout}s") from e


def _git(*args: str, cwd: Path | None = None, check: bool = True) -> str:
    out = _run(["git", *args], cwd or REPO)
    if check and out.returncode != 0:
        raise CodeChangeError(f"git {args[0]} failed: {(out.stderr or out.stdout).strip()[:300]}")
    return out.stdout


def _tail(text: str, lines: int) -> str:
    return "\n".join((text or "").strip().splitlines()[-lines:])


def _guarded() -> set[str]:
    """Repo-relative paths listed in CompanionGuard's golden manifest."""
    try:
        manifest = json.loads(paths.GUARD_MANIFEST.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return set()
    out: set[str] = set()
    for key in manifest:
        full = Path(key) if Path(key).is_absolute() else REPO / key
        try:
            out.add(full.resolve().relative_to(REPO.resolve()).as_posix())
        except ValueError:
            continue
    return out


def check_path(rel: str) -> str:
    """Normalise a repo-relative path; refuse anything outside Fred's reach."""
    raw = (rel or "").strip().replace(chr(92), "/")
    while raw.startswith("./"):
        raw = raw[2:]
    pure = PurePosixPath(raw)
    if (not raw or pure.is_absolute() or ":" in raw
            or any(part.startswith(".") for part in pure.parts)):
        raise CodeChangeError(f"bad path {rel!r}: give it relative to your repo, "
                              "e.g. agent/core/brain.py")
    norm = pure.as_posix()
    if not norm.startswith(ALLOWED_TOPS):
        raise CodeChangeError(f"{norm}: only agent/ and tests/ can change through this path")
    if pure.suffix not in ALLOWED_SUFFIXES:
        raise CodeChangeError(f"{norm}: only {', '.join(sorted(ALLOWED_SUFFIXES))} files")
    if norm.lower() in _OFF_LIMITS_LOWER or norm.lower() in {g.lower() for g in _guarded()}:
        raise CodeChangeError(f"{norm} defines your own limits; only the owner changes it")
    return norm


def diff_text(base: str, commit: str) -> str:
    """The diff of a proposed change, read from git itself; '' when it cannot be had.

    The second reader takes the diff from here, not from the review file: that file lies
    in a folder Fred can write to, and its text is cut at a heading his own words can hold.
    """
    if not (_SHA_RE.fullmatch(base or "") and _SHA_RE.fullmatch(commit or "")):
        return ""
    try:
        return _git("diff", f"{base}..{commit}")
    except CodeChangeError:
        return ""


def _master_file(rel: str) -> tuple[str | None, str | None]:
    """(blob sha, text) of rel on master, or (None, None) when master has no such file."""
    sha = _git("rev-parse", "--verify", "--quiet", f"{MAIN_BRANCH}:{rel}", check=False).strip()
    if not sha:
        return None, None
    return sha, _git("show", f"{MAIN_BRANCH}:{rel}")


def _require_main_branch() -> None:
    head = _git("symbolic-ref", "--short", "HEAD", check=False).strip()
    if head != MAIN_BRANCH:
        raise CodeChangeError(f"your repo is on '{head or 'a detached HEAD'}', not "
                              f"{MAIN_BRANCH}; ask the owner")


def _remove_tree(tree: Path) -> None:
    _git("worktree", "remove", "--force", str(tree), check=False)
    if tree.exists():
        shutil.rmtree(tree, ignore_errors=True)
    _git("worktree", "prune", check=False)


def _prune_stale_branches() -> None:
    """Delete fred/* branches whose approval has certainly expired."""
    out = _git("for-each-ref", "--format=%(refname:short) %(committerdate:unix)",
               f"refs/heads/{BRANCH_PREFIX}", check=False)
    cutoff = time.time() - STALE_BRANCH_DAYS * 86400
    for line in out.splitlines():
        name, _, stamp = line.partition(" ")
        if stamp.strip().isdigit() and int(stamp) < cutoff:
            _git("branch", "-D", name, check=False)


_TOOL_DEF = re.compile(r'^([+-])\s*@tool\(\s*"([A-Za-z0-9_]+)"', re.MULTILINE)
_JOB_DEF = re.compile(r'^([+-]).*?\bscheduler\.add_(?:daily|interval)\(\s*f?"([^"]+)"',
                      re.MULTILINE)


def additions(diff: str, created: list[str]) -> dict[str, list[str]]:
    """New tools, modules and scheduled jobs in a change: the evidence behind a claim that
    it gives Fred a new capability (selfmod/critique.py checks commitments against it).

    A definition that also appears on a removed line was edited, not added.
    """
    def new(pattern: re.Pattern[str]) -> list[str]:
        found = pattern.findall(diff)
        return sorted({n for sign, n in found if sign == "+"} - {n for sign, n in found if sign == "-"})
    return {"tools": new(_TOOL_DEF), "jobs": new(_JOB_DEF),
            "modules": sorted(r for r in created if r.startswith("agent/") and r.endswith(".py"))}


def risk_flags(diff: str) -> list[str]:
    """Labels for the reaching calls in a diff's added lines, e.g. 'network (httpx)'."""
    added = "\n".join(line[1:] for line in diff.splitlines()
                      if line.startswith("+") and not line.startswith("+++"))
    out: list[str] = []
    for label, pattern in _FLAGS:
        hits = sorted({m.group(0) for m in pattern.finditer(added)})
        if hits:
            out.append(f"{label} ({', '.join(hits[:4])})")
    return out


def _run_checks(tree: Path) -> str:
    """Import check plus the whole suite inside `tree`; return pytest's summary line.

    This EXECUTES Fred's code, so only merge() calls it, after the owner's approval.
    """
    # The scratch tree is not two levels below WORK, so name the real tree explicitly.
    env = {**os.environ, "COMPANION_WORK_ROOT": str(paths.WORK_ROOT)}
    smoke = _run([str(PYTHON), "-c", "import agent.runtime"], tree, timeout=180, env=env)
    if smoke.returncode != 0:
        raise CodeChangeError("import check failed (python -c 'import agent.runtime'):\n"
                              + _tail(smoke.stderr, 20))
    run = _run([str(PYTHON), "-m", "pytest", "tests", "-q", "-p", "no:cacheprovider"],
               tree, timeout=TEST_TIMEOUT, env=env)
    summary = _tail(run.stdout, 1) or "no test output"
    if run.returncode != 0:
        raise CodeChangeError(f"tests failed ({summary}):\n{_tail(run.stdout, 40)}")
    return summary


# ------------------------------------------------------------------ stage
def _stage_root(slug: str) -> Path:
    if not SLUG_RE.fullmatch(slug or ""):
        raise CodeChangeError("slug must be 3-40 characters of a-z, 0-9 and '-', "
                              "e.g. boundary-write")
    return STAGING_DIR / slug


def _load(root: Path) -> dict[str, Any]:
    try:
        return json.loads((root / "change.json").read_text(encoding="utf-8"))
    except FileNotFoundError:
        return {"files": {}}
    except ValueError as e:
        raise CodeChangeError(f"the staging record is corrupt ({e}); discard and stage "
                              "again") from e


def stage(slug: str, action: str, path: str = "", old: str = "", new: str = "") -> str:
    """Record one edit under workspace/code_changes/<slug>/; return a status line for Fred."""
    root = _stage_root(slug)
    action = (action or "").strip().lower()
    if action == "discard":
        shutil.rmtree(root, ignore_errors=True)
        return f"discarded everything staged under '{slug}'"
    if action not in ("edit", "create"):
        raise CodeChangeError("action must be edit, create or discard")
    rel = check_path(path)
    with _lock:
        record = _load(root)
        files: dict[str, dict[str, str | None]] = record.setdefault("files", {})
        staged = root / "files" / rel
        if rel in files:
            current: str | None = staged.read_bytes().decode("utf-8")
        else:
            if len(files) >= MAX_FILES:
                raise CodeChangeError(f"one change may touch at most {MAX_FILES} files")
            base, current = _master_file(rel)
            files[rel] = {"base": base}
        if action == "create":
            updated = new
        else:
            if current is None:
                raise CodeChangeError(f"{rel} does not exist yet; use action='create' for a "
                                      "new file")
            if not old:
                raise CodeChangeError("'old' must be the exact text to replace, copied from "
                                      "the file")
            hits = current.count(old)
            if hits != 1:
                hint = ("copy it exactly, indentation included" if hits == 0
                        else "include more surrounding lines so it is unique")
                raise CodeChangeError(f"'old' text found {hits} times in {rel}; it must match "
                                      f"exactly once ({hint})")
            updated = current.replace(old, new, 1)
        if len(updated) > MAX_FILE_CHARS:
            raise CodeChangeError(f"{rel} would be {len(updated)} chars "
                                  f"(limit {MAX_FILE_CHARS})")
        if rel.endswith(".py"):
            try:
                compile(updated, rel, "exec")
            except SyntaxError as e:
                raise CodeChangeError(f"{rel} would not compile: line {e.lineno}: "
                                      f"{e.msg}") from e
        staged.parent.mkdir(parents=True, exist_ok=True)
        staged.write_bytes(updated.encode("utf-8"))
        record["updated"] = time.strftime("%Y-%m-%dT%H:%M:%S")
        atomic_write_text(root / "change.json", json.dumps(record, indent=1))
    return (f"staged {action} of {rel} under '{slug}' ({len(files)} file(s) staged). When "
            "the change and a test for it are staged, submit it with propose_change "
            f'kind=code_change payload {{"slug": "{slug}", "title": "...", "why": "..."}}')


# ------------------------------------------------------------------ propose
def prepare(slug: str, title: str, why: str) -> dict[str, Any]:
    """Commit the staged change on its own branch, running none of it; return its spec.

    Raises CodeChangeError (written for Fred) when anything is wrong; in that case no
    branch and no worktree are left behind.
    """
    root = _stage_root(slug)
    title = " ".join((title or "").split())[:100]
    why = (why or "").strip()
    if len(title) < 8:
        raise CodeChangeError("give the change a title of at least 8 characters")
    if len(why) < 20:
        raise CodeChangeError("'why' must say what this changes for you and how you will "
                              "know it worked")
    with _lock:
        record = _load(root)
        files = sorted(record.get("files", {}))
        if not files:
            raise CodeChangeError(f"nothing is staged under '{slug}'")
        # A staged file that was written after reading a file from outside the project
        # folders does not become a commit, a review file and a card (audit round 4: a
        # later, clean waking proposed what a marked one had written into the folder).
        from agent.core import pc_tools
        marked = [rel for rel in [*files, "change.json"]
                  if pc_tools._carries_mark(
                      ((root / "files" / rel) if rel != "change.json" else root / rel).resolve())]
        if marked:
            raise CodeChangeError(
                f"{marked[0]} was written in a conversation that had read a file from "
                "outside your project folders, so it is not proposed as code. Stage the "
                "change again, from what you remember, in a conversation that has read no "
                "such file.")
        _require_main_branch()
        for rel in files:
            check_path(rel)
            if _master_file(rel)[0] != record["files"][rel]["base"]:
                raise CodeChangeError(f"{rel} changed on {MAIN_BRANCH} after you staged it; "
                                      f"discard '{slug}' and stage again on the new version")
        _prune_stale_branches()
        base = _git("rev-parse", MAIN_BRANCH).strip()
        branch = f"{BRANCH_PREFIX}{slug}-{time.strftime('%m%d%H%M')}"
        tree = WORKTREE_DIR / branch.replace("/", "_")
        WORKTREE_DIR.mkdir(parents=True, exist_ok=True)
        if tree.exists():
            _remove_tree(tree)
        _git("worktree", "add", "-b", branch, str(tree), base)
        try:
            for rel in files:
                target = tree / rel
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_bytes((root / "files" / rel).read_bytes())
            # Compare what would be committed, not `git status`: with autocrlf a file that
            # only changed line endings shows as modified there yet commits as nothing.
            _git("add", "--", *files, cwd=tree)
            if _run(["git", "diff", "--cached", "--quiet"], tree).returncode == 0:
                raise CodeChangeError(f"the staged files are identical to {MAIN_BRANCH}: "
                                      "nothing to propose")
            # No checks here: they would execute Fred's code before the owner has read it.
            _git(*_FRED, "commit", "-q", "-m", f"{COMMIT_PREFIX}{title}", "-m", why, cwd=tree)
            commit = _git("rev-parse", "HEAD", cwd=tree).strip()
            # What the commit really touches, asked of git, not of the staging record: a
            # name that reaches a file by another spelling is caught here whatever it was.
            for touched in _git("diff", "--name-only", "-z", f"{base}..{commit}").split("\0"):
                if touched:
                    check_path(touched)
        except Exception:
            _remove_tree(tree)
            _git("branch", "-D", branch, check=False)
            raise
        _remove_tree(tree)
        stat = _git("diff", "--stat", f"{base}..{commit}")
        diff = _git("diff", f"{base}..{commit}")
    modified = [rel for rel in files if record["files"][rel]["base"]]
    adds = additions(diff, [rel for rel in files if not record["files"][rel]["base"]])
    flags = risk_flags(diff)
    review = _write_review(title, why, branch, commit, base, files, flags, stat, diff, slug)
    LOG.info("code change prepared: %s %s (nothing run yet)", branch, commit[:8])
    return {
        "prepared": True, "slug": slug, "title": title, "why": why[:1500],
        "branch": branch, "commit": commit, "base": base, "files": files,
        "core": [f for f in files if f in CORE_FILES],
        "tests_changed": [f for f in modified if f.startswith("tests/")],
        "stat": (stat.strip().splitlines() or [""])[-1].strip(),
        "tests": TESTS_AFTER_CONFIRM, "flags": flags, "adds": adds,
        "review": str(review), "diff_head": diff[:1500],
    }


def _write_review(title: str, why: str, branch: str, commit: str, base: str,
                  files: list[str], flags: list[str], stat: str, diff: str, slug: str) -> Path:
    REVIEW_DIR.mkdir(parents=True, exist_ok=True)
    dest = REVIEW_DIR / f"{time.strftime('%Y-%m-%d')}_{slug}_{commit[:8]}.md"
    fence = "````"  # a diff can itself contain ``` lines
    atomic_write_text(dest, (
        f"# Code change from Fred: {title}\n\n"
        f"- branch `{branch}`, commit `{commit[:12]}`, based on {MAIN_BRANCH} `{base[:12]}`\n"
        f"- tests: {TESTS_AFTER_CONFIRM}\n"
        f"- added lines reach: {'; '.join(flags) or 'nothing flagged (a keyword scan)'}\n"
        f"- files: {', '.join(files)}\n\n"
        f"## Why\n\n{why}\n\n"
        f"## Diff stat\n\n{fence}\n{stat.rstrip()}\n{fence}\n\n"
        f"## Diff\n\n{fence}diff\n{diff.rstrip()}\n{fence}\n"))
    return dest


def enrich(spec: dict[str, Any]) -> tuple[str, dict[str, Any]]:
    """Broker enricher: the card the owner reads on his phone, and the spec frozen without the
    diff head.

    Plain words and no code (design decision, 2026-11-22: a diff is unreadable on a chat screen and he
    does not review diffs). What he needs to decide: what changes, whether the new lines
    reach outside Fred, and what happens after he approves. The diff is in the review file.
    """
    if not spec.get("prepared"):
        raise CodeChangeError("code changes go through propose_change kind=code_change")
    files = list(spec["files"])
    tests = sum(f.startswith("tests/") for f in files)
    lines = [" ".join(str(spec["why"]).split())[:CARD_WHY_CHARS],
             "",
             f"Size: {len(files) - tests} code file(s), {tests} test file(s)."
             + ("" if tests else " ⚠️ It comes with no test.")]
    flags = [str(f).split(" (")[0] for f in spec.get("flags") or []]
    if flags:
        lines.append("⚠️ The new lines reach outside my own code: " + "; ".join(flags) + ".")
    else:
        lines.append("The new lines stay inside my own code: no network, programs, files or "
                     "secrets (a keyword scan).")
    if spec["core"]:
        lines.append("⚠️ It touches code that every waking runs through.")
    if spec["tests_changed"]:
        lines.append("⚠️ It changes existing tests.")
    lines += ["After you approve, my whole test suite runs first; it goes live only if every "
              "test passes.",
              f"Full diff on your PC: {spec['review']}"]
    return "\n".join(lines), {k: v for k, v in spec.items() if k != "diff_head"}


# ------------------------------------------------------------------ merge
def merge(spec: dict[str, Any]) -> str:
    """Executor: check an approved change, then put it onto master. Returns one line.

    The checks here are the first time any of Fred's staged code runs. A red run merges
    nothing and drops the branch (the review file keeps the diff; the staging stays, so
    Fred can fix it and propose again).
    """
    branch, commit = str(spec.get("branch", "")), str(spec.get("commit", ""))
    if not (_BRANCH_RE.fullmatch(branch) and _SHA_RE.fullmatch(commit)):
        raise CodeChangeError("malformed code_change spec")
    with _lock:
        tip = _git("rev-parse", "--verify", "--quiet", f"refs/heads/{branch}",
                   check=False).strip()
        if tip != commit:
            raise CodeChangeError(f"{branch} no longer points at the approved commit; "
                                  "nothing was merged")
        _require_main_branch()
        # The checks take a minute or more, and master can move meanwhile: a skill the owner
        # approves on his next card, a memory commit. On 2026-11-29 he approved a code
        # change and, 30 seconds later, a skill; the skill's commit landed while the suite
        # ran and the fast-forward refused, so an approved, passing change was lost. What
        # was tested must be what lands, so it is replayed and tested again on the new
        # master, a few times at most.
        for _attempt in range(MERGE_ATTEMPTS):
            master = _git("rev-parse", MAIN_BRANCH).strip()
            try:
                target, tests = _checked(master, branch, commit, str(spec.get("base", "")))
            except CodeChangeError:
                _git("branch", "-D", branch, check=False)
                raise
            if _git("rev-parse", MAIN_BRANCH).strip() == master:
                break
            LOG.info("master moved while %s was being checked; checking again", branch)
        else:
            raise CodeChangeError(
                f"{MAIN_BRANCH} kept changing while {branch} was being checked, so nothing was "
                "merged. The change itself is fine: propose it again unchanged")
        _fast_forward(target)
        _git("branch", "-D", branch, check=False)
    _clear_staging(str(spec.get("slug", "")))
    LOG.info("code change merged: %s -> %s", branch, target[:8])
    return f"merged {commit[:8]} into {MAIN_BRANCH} ({tests})"


def _checked(master: str, branch: str, commit: str, base: str) -> tuple[str, str]:
    """Run the approved change's checks in a scratch tree; return (commit to land, summary).

    If master moved after the proposal, the commit is first replayed onto it (linear
    history, see the module docstring), so what is tested is exactly what lands.
    """
    tree = WORKTREE_DIR / f"check_{commit[:8]}"
    WORKTREE_DIR.mkdir(parents=True, exist_ok=True)
    if tree.exists():
        _remove_tree(tree)
    moved = master != base
    _git("worktree", "add", "--detach", str(tree), master if moved else commit)
    try:
        if moved:
            out = _run(["git", *_FRED, "cherry-pick", commit], tree)
            if out.returncode != 0:
                _git("cherry-pick", "--abort", cwd=tree, check=False)
                raise CodeChangeError(f"{branch} conflicts with the current {MAIN_BRANCH}; "
                                      "stage it again on the new version")
        tests = _run_checks(tree)
        return _git("rev-parse", "HEAD", cwd=tree).strip(), tests
    finally:
        _remove_tree(tree)


def _clear_staging(slug: str) -> None:
    """A merged change's staging is spent; left behind it would block the next one."""
    if SLUG_RE.fullmatch(slug or ""):
        shutil.rmtree(STAGING_DIR / slug, ignore_errors=True)


def _fast_forward(target: str) -> None:
    """Move master in the live checkout; retry while a memory commit holds the index."""
    for attempt in range(3):
        out = _run(["git", "merge", "--ff-only", "-q", target], REPO)
        if out.returncode == 0:
            return
        err = (out.stderr or out.stdout).strip()
        if "index.lock" not in err or attempt == 2:
            raise CodeChangeError(f"could not move {MAIN_BRANCH} forward: {err[:300]}")
        time.sleep(2)


def drop_branch(branch: str) -> None:
    """Delete a refused proposal's branch; its review file keeps the diff."""
    if _BRANCH_RE.fullmatch(branch or ""):
        with _lock:
            _git("branch", "-D", branch, check=False)


def request_restart() -> None:
    """Ask the supervisor to restart Fred, so merged code is what runs."""
    atomic_write_text(RESTART_FILE, time.strftime("%Y-%m-%dT%H:%M:%S") + " code change merged\n")
    LOG.info("restart requested to load merged code")
