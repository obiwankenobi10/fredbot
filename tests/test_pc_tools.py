"""Offline tests for the constrained PC access — jail escapes must all fail."""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pytest

from agent.common import paths
from agent.core import pc_tools


# ---------------------------------------------------------------- jail escapes
@pytest.mark.parametrize("bad", [
    r"C:\Windows\System32\drivers\etc\hosts",
    str(Path.home()) + r"\.claude\.credentials.json",
    str(Path.home()),
    str(paths.WORK_ROOT) + r"\..\..\..\Windows",   # traversal out of the jail
    "",
])
def test_paths_outside_jail_refused(bad):
    with pytest.raises(pc_tools.PcToolError):
        pc_tools._safe_path(bad)


def test_secret_files_refused_even_inside_jail():
    # A .env inside the allowed root must still be refused by name.
    with pytest.raises(pc_tools.PcToolError):
        pc_tools._safe_path(str(paths.WORK_ROOT / ".env"))
    with pytest.raises(pc_tools.PcToolError):
        pc_tools._safe_path(str(paths.HOME / "config.json"))
    with pytest.raises(pc_tools.PcToolError):
        pc_tools._safe_path(str(paths.HOME / "key.pem"))


def test_allowed_paths_accepted():
    assert pc_tools._safe_path(str(paths.HOME / "README.md")).name == "README.md"
    assert pc_tools._safe_path(str(paths.WORK_ROOT)) == paths.WORK_ROOT.resolve()


# ------------------------------------------------------------ command allowlist
@pytest.mark.parametrize("program,args", [
    ("python", ["-c", "print(1)"]),          # arbitrary interpreter
    ("cmd", ["/c", "dir"]),                  # shell
    ("powershell", ["-Command", "ls"]),
    ("git", ["push"]),                       # write subcommand
    ("git", ["commit", "-m", "x"]),
    ("git", []),                             # no subcommand
    ("git", ["log", "--output=/tmp/x"]),     # dangerous arg
])
def test_disallowed_commands_refused(program, args):
    with pytest.raises(pc_tools.PcToolError):
        pc_tools.run_command(program, args)


# Since audit round 4 git is refused in a folder whose .git is a file (a linked worktree). The
# pre-merge check runs the suite in such a worktree, so these two live-repo reads cannot run
# there; the refusal itself is tested above and below. In the real folder they still run.
own_repo_only = pytest.mark.skipif(
    not (paths.HOME / ".git").is_dir(),
    reason="the check runs in a linked worktree, where git is refused on purpose")


@own_repo_only
def test_allowed_git_read_command_works():
    out = pc_tools.run_command("git", ["log", "--oneline", "-3"], cwd=str(paths.HOME))
    assert isinstance(out, str) and out.strip()


def test_run_command_cwd_is_jailed():
    with pytest.raises(pc_tools.PcToolError):
        pc_tools.run_command("git", ["status"], cwd=r"C:\Windows")


# ------------------------------------------------------------------- read/list
def test_read_and_list_within_jail():
    listing = pc_tools.list_dir(str(paths.HOME))
    assert "agent" in listing
    content = pc_tools.read_file(str(paths.HOME / "README.md"))
    assert "Fred" in content


def test_search_file_locates_without_full_read():
    """search_file must find content that read_file's cap could hide."""
    out = pc_tools.search_file(str(paths.HOME / "README.md"), "memory")
    assert "line " in out and "memory" in out.lower()


def test_search_file_reports_no_match_cleanly():
    out = pc_tools.search_file(str(paths.HOME / "README.md"), "zzz_not_present_zzz")
    assert "no matches" in out


def test_search_file_is_jailed_and_validated():
    with pytest.raises(pc_tools.PcToolError):
        pc_tools.search_file(r"C:\Windows\win.ini", "x")
    with pytest.raises(pc_tools.PcToolError):
        pc_tools.search_file(str(paths.HOME / "README.md"), "")


def test_search_file_beats_truncation_on_long_files(tmp_path, monkeypatch):
    """The point of search_file: content past read_file's cap is still findable."""
    monkeypatch.setattr(pc_tools, "ALLOWED_ROOTS", (tmp_path.resolve(),))
    big = tmp_path / "long.txt"          # until 2026-12-02 a file in Fred's live folder
    filler = "\n".join(f"filler line {i}" for i in range(20000))
    big.write_text(filler + "\nNEEDLE_AT_THE_END here\n", encoding="utf-8")
    try:
        assert "NEEDLE_AT_THE_END" not in pc_tools.read_file(str(big))   # hidden by the cap
        assert "NEEDLE_AT_THE_END" in pc_tools.search_file(str(big), "NEEDLE_AT_THE_END")
    finally:
        big.unlink(missing_ok=True)


def test_read_file_rejects_directory():
    with pytest.raises(pc_tools.PcToolError):
        pc_tools.read_file(str(paths.HOME))


def test_read_file_truncates(tmp_path, monkeypatch):
    monkeypatch.setattr(pc_tools, "ALLOWED_ROOTS", (tmp_path.resolve(),))
    big = tmp_path / "big.txt"
    big.write_text("x" * (pc_tools.MAX_FILE_CHARS + 500), encoding="utf-8")
    try:
        out = pc_tools.read_file(str(big))
        assert "truncated" in out
        assert len(out) < pc_tools.MAX_FILE_CHARS + 200
    finally:
        big.unlink(missing_ok=True)


# ------------------------------------------ git reads the repository, nothing else
# 2026-12-02 (Gemini review, reproduced): `git diff NUL C:\\Windows\\win.ini` printed the file,
# with or without --no-index, so it would have printed any secret on the PC. `git branch -D`
# reached git.
OUTSIDE = r"C:\Windows\win.ini"


@pytest.mark.parametrize("args", [
    ["diff", "--no-index", "NUL", OUTSIDE],
    ["diff", "README.md", OUTSIDE],                       # the same without the flag
    ["diff", "--", "README.md", r"..\..\..\..\..\..\..\..\Windows\win.ini"],
    ["diff", "--no-index", "README.md", "OPERATIONS.md"],
    ["diff", "--ext-diff"],
    ["diff", "NUL", "README.md"],
    ["branch", "-D", "master"],
    ["branch", "a-new-branch"],
    ["branch", "-f", "master", "HEAD~1"],
    ["branch", "-m", "other"],
])
def test_git_cannot_read_outside_the_repository_or_change_a_branch(args):
    with pytest.raises(pc_tools.PcToolError):
        pc_tools.run_command("git", args, cwd=str(paths.HOME))


def test_git_diff_is_refused_where_there_is_no_repository(monkeypatch, tmp_path):
    (tmp_path / "a.txt").write_text("one", encoding="utf-8")
    (tmp_path / "b.txt").write_text("two", encoding="utf-8")
    monkeypatch.setattr(pc_tools, "ALLOWED_ROOTS", (tmp_path.resolve(),))
    monkeypatch.setattr(pc_tools, "_git_top", lambda workdir: None)
    with pytest.raises(pc_tools.PcToolError, match="only inside a git repository"):
        pc_tools.run_command("git", ["diff", "a.txt", "b.txt"], cwd=str(tmp_path))


def test_git_diff_does_not_show_a_file_with_a_secret_name(monkeypatch, tmp_path):
    import subprocess
    (tmp_path / "config.json").write_text("{}", encoding="utf-8")
    monkeypatch.setattr(pc_tools, "ALLOWED_ROOTS", (tmp_path.resolve(),))
    subprocess.run(["git", "init", "-q"], cwd=str(tmp_path), check=True)   # a repository of its own
    with pytest.raises(pc_tools.PcToolError, match="protected"):
        pc_tools.run_command("git", ["diff", "--", "config.json"], cwd=str(tmp_path))


@own_repo_only
def test_git_reads_inside_the_repository_still_work():
    assert pc_tools.run_command("git", ["branch", "--list"], cwd=str(paths.HOME)).strip()
    for args in (["diff", "--stat"], ["diff", "--stat", "HEAD~1", "--", "README.md"],
                 ["diff", "HEAD~1..HEAD", "--stat"], ["diff", "--stat=80", "HEAD"]):
        out = pc_tools.run_command("git", args, cwd=str(paths.HOME))
        assert "error:" not in out and "fatal:" not in out
