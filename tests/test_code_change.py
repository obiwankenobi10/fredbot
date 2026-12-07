"""Fred's gated code path: stage -> branch -> the owner's CONFIRM -> checks -> master.

Context: on 2026-11-08 the owner told Fred it was not developing itself, and the log agreed:
a week of GOALS.md edits, no capability. Fred could not write code at all, so
"development" could only mean a skill draft. These tests run the real git and pytest
plumbing against a scratch repo, never the live one.

The same day's first version ran the suite at PROPOSE time, which executed Fred-written
code with the owner's rights before anyone had read it. The marker tests below pin the fix:
nothing staged runs until merge(), which only runs after CONFIRM.
"""
from __future__ import annotations

import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import pytest

from agent.selfmod import code_change as cc

SEP = chr(92)
HEADER = ("import sys, pathlib\n"
          "sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))\n"
          "from agent import runtime\n\n")
TEST_TWO = HEADER + "def test_two():\n    assert runtime.VALUE == 2\n"


def git(root: Path, *args: str) -> str:
    return subprocess.run(["git", *args], cwd=str(root), capture_output=True, text=True,
                          check=True).stdout


def commit_all(root: Path, msg: str) -> None:
    git(root, "add", "-A")
    git(root, "-c", "user.name=t", "-c", "user.email=t@t", "commit", "-q", "-m", msg)


@pytest.fixture()
def repo(tmp_path, monkeypatch):
    """A scratch companion repo on master with a passing suite, wired into code_change."""
    root = tmp_path / "companion"
    for d in ("agent/core", "tests"):
        (root / d).mkdir(parents=True)
    (root / "agent" / "__init__.py").write_text("", encoding="utf-8")
    (root / "agent" / "core" / "__init__.py").write_text("", encoding="utf-8")
    (root / "agent" / "runtime.py").write_text("VALUE = 1\n", encoding="utf-8")
    (root / "agent" / "core" / "brain.py").write_text("def think():\n    return 'ok'\n",
                                                      encoding="utf-8")
    (root / "tests" / "test_basic.py").write_text(
        HEADER + "def test_value():\n    assert runtime.VALUE >= 1\n", encoding="utf-8")
    git(root, "init", "-q", "-b", "master")
    commit_all(root, "init")
    monkeypatch.setattr(cc, "REPO", root)
    monkeypatch.setattr(cc, "STAGING_DIR", tmp_path / "staging")
    monkeypatch.setattr(cc, "REVIEW_DIR", tmp_path / "reviews")
    monkeypatch.setattr(cc, "WORKTREE_DIR", tmp_path / "worktrees")
    monkeypatch.setattr(cc, "PYTHON", Path(sys.executable))
    monkeypatch.setattr(cc, "RESTART_FILE", tmp_path / "recycle.request")
    return root


def proposed() -> dict:
    cc.stage("tweak", "edit", "agent/runtime.py", "VALUE = 1", "VALUE = 2")
    cc.stage("tweak", "create", "tests/test_tweak.py", new=TEST_TWO)
    return cc.prepare("tweak", "Raise the value to two",
                      "so that the new test shows the change works")


# ------------------------------------------------------------------ reach
@pytest.mark.parametrize("bad", [
    "C:/Windows/x.py", "/etc/x.py", "../escape.py", "agent/../../x.py", "identity/GOALS.md",
    "README.md", "supervisor.py", "agent/core/approval.py", "agent/core/policy.py",
    "agent/selfmod/code_change.py", "agent/common/paths.py", "agent/core/pc_tools.py",
    "agent/core/capabilities.py", "agent/common/secrets_store.py",
    "agent/common/logging_setup.py", "agent/.hidden/x.py", "agent/tool.exe", "",
])
def test_paths_outside_reach_are_refused(bad):
    with pytest.raises(cc.CodeChangeError):
        cc.check_path(bad)


def test_windows_separators_are_normalised():
    assert cc.check_path(SEP.join(["agent", "core", "brain.py"])) == "agent/core/brain.py"


# ------------------------------------------------------------------ stage
def test_an_edit_must_match_exactly_once(repo):
    with pytest.raises(cc.CodeChangeError, match="0 times"):
        cc.stage("tweak", "edit", "agent/runtime.py", "VALUE = 9", "VALUE = 3")
    cc.stage("dup", "create", "agent/dup.py", new="x = 1\nx = 1\n")
    with pytest.raises(cc.CodeChangeError, match="2 times"):
        cc.stage("dup", "edit", "agent/dup.py", "x = 1", "x = 2")


def test_python_must_still_compile(repo):
    with pytest.raises(cc.CodeChangeError, match="would not compile"):
        cc.stage("tweak", "edit", "agent/runtime.py", "VALUE = 1", "VALUE = (")


def test_editing_a_missing_file_points_to_create(repo):
    with pytest.raises(cc.CodeChangeError, match="create"):
        cc.stage("tweak", "edit", "agent/new.py", "a", "b")


def test_edits_accumulate_and_discard_drops_them(repo):
    cc.stage("tweak", "edit", "agent/core/brain.py", "'ok'", "'fine'")
    cc.stage("tweak", "edit", "agent/core/brain.py", "def think", "def reason")
    staged = (cc.STAGING_DIR / "tweak" / "files" / "agent" / "core" / "brain.py").read_text(
        encoding="utf-8")
    assert "def reason" in staged and "'fine'" in staged
    cc.stage("tweak", "discard")
    assert not (cc.STAGING_DIR / "tweak").exists()


# ------------------------------------------------------------------ propose
def marker_test(marker: Path) -> str:
    """A test module that leaves a file behind the moment anything imports it."""
    return ("import pathlib\n"
            f"pathlib.Path({marker.as_posix()!r}).write_text('ran', encoding='utf-8')\n\n"
            "def test_marker():\n    assert True\n")


def test_a_proposal_becomes_a_branch_and_a_review(repo):
    spec = proposed()
    assert spec["prepared"] and spec["files"] == ["agent/runtime.py", "tests/test_tweak.py"]
    assert spec["tests"] == cc.TESTS_AFTER_CONFIRM
    assert git(repo, "rev-parse", spec["branch"]).strip() == spec["commit"]
    assert git(repo, "rev-parse", "master").strip() == spec["base"], "master is untouched"
    review = Path(spec["review"]).read_text(encoding="utf-8")
    assert "VALUE = 2" in review and spec["title"] in review
    assert not any(cc.WORKTREE_DIR.iterdir()), "the scratch worktree is removed"
    assert spec["core"] == ["agent/runtime.py"] and spec["tests_changed"] == []
    assert spec["adds"] == {"tools": [], "jobs": [], "modules": []}, "a new test is no module"


def test_additions_name_what_a_new_capability_claim_rests_on():
    diff = ('+    @tool("watch_runs", "Watch a study run")\n'
            '-    @tool("read_file", "old description")\n'
            '+    @tool("read_file", "new description")\n'
            '+    scheduler.add_daily("run-watch", 8, 0, job_watch,\n'
            '+    scheduler.add_interval(f"poll-{name}", 60, job_poll)\n')
    adds = cc.additions(diff, ["agent/senses/run_watch.py", "tests/test_run_watch.py"])
    assert adds["tools"] == ["watch_runs"], "an edited definition is not a new tool"
    assert adds["jobs"] == ["poll-{name}", "run-watch"]
    assert adds["modules"] == ["agent/senses/run_watch.py"], "tests are not modules"


def test_nothing_staged_runs_before_confirm_and_merge_runs_it(repo, tmp_path):
    marker = tmp_path / "ran.marker"
    cc.stage("probe", "create", "tests/test_probe.py", new=marker_test(marker))
    spec = cc.prepare("probe", "A test that leaves a marker", "proves when staged code runs")
    assert not marker.exists(), "proposing must not execute Fred's code"
    cc.merge(cc.enrich(spec)[1])
    assert marker.exists(), "the checks after CONFIRM do run it"


def test_red_tests_after_confirm_merge_nothing(repo):
    cc.stage("broken", "create", "tests/test_broken.py",
             new="def test_no():\n    assert False\n")
    spec = cc.prepare("broken", "A change whose test fails", "to prove a red suite cannot merge")
    with pytest.raises(cc.CodeChangeError, match="tests failed"):
        cc.merge(cc.enrich(spec)[1])
    assert git(repo, "rev-parse", "master").strip() == spec["base"], "nothing merged"
    assert not git(repo, "branch", "--list", "fred/*").strip(), "the dead branch is dropped"
    assert not any(cc.WORKTREE_DIR.iterdir())
    assert (cc.STAGING_DIR / "broken").is_dir(), "the staging stays, so Fred can fix it"


def test_risk_flags_name_the_calls_a_reviewer_should_read_first():
    diff = ("+++ b/agent/x.py\n"
            "+import subprocess, httpx\n"
            "+subprocess.run(['cmd'])\n"
            "+pattern = re.compile('x')\n"
            "+self.broker.approve()\n"
            "-import ctypes\n"
            " get_secret('kept as context, not added')\n")
    flags = cc.risk_flags(diff)
    assert any(f.startswith("runs programs (subprocess)") for f in flags)
    assert any(f.startswith("network (httpx)") for f in flags)
    assert any(f.startswith("approval wiring (broker)") for f in flags)
    joined = " ".join(flags)
    assert "ctypes" not in joined and "get_secret" not in joined, "only ADDED lines count"
    assert "dynamic code" not in joined, "re.compile is not dynamic code"
    assert cc.risk_flags("+x = 1\n") == []


def test_a_file_changed_on_master_after_staging_is_refused(repo):
    cc.stage("tweak", "edit", "agent/runtime.py", "VALUE = 1", "VALUE = 2")
    (repo / "agent" / "runtime.py").write_text("VALUE = 5\n", encoding="utf-8")
    commit_all(repo, "someone else changed it")
    with pytest.raises(cc.CodeChangeError, match="changed on master"):
        cc.prepare("tweak", "Raise the value to two", "this must not overwrite the newer master")


def test_identical_files_are_not_a_change(repo):
    cc.stage("same", "create", "agent/runtime.py", new="VALUE = 1\n")
    with pytest.raises(cc.CodeChangeError, match="identical"):
        cc.prepare("same", "A change that changes nothing", "should be refused before tests")


def test_a_vague_proposal_is_refused(repo):
    cc.stage("tweak", "edit", "agent/runtime.py", "VALUE = 1", "VALUE = 2")
    with pytest.raises(cc.CodeChangeError, match="title"):
        cc.prepare("tweak", "fix", "a reason that is long enough")
    with pytest.raises(cc.CodeChangeError, match="why"):
        cc.prepare("tweak", "Raise the value", "because")


# ------------------------------------------------------------------ card and merge
def test_the_card_shows_what_owner_needs_and_freezes_the_rest(repo):
    spec = proposed()
    card, frozen = cc.enrich(spec)
    assert spec["why"][:60] in card and spec["review"] in card
    assert "goes live only if every test passes" in card
    assert "stay inside my own code" in card, "this diff adds no reaching calls"
    assert "VALUE = 2" not in card and "@@" not in card, "no diff in the chat (design decision, 2026-11-22)"
    assert "touches code that every waking runs through" in card
    assert len(card) < 900, "it is read on a phone"
    assert "diff_head" not in frozen and frozen["commit"] == spec["commit"]
    with pytest.raises(cc.CodeChangeError):
        cc.enrich({"title": "forged", "branch": "fred/x-00000000"})


def test_merge_fast_forwards_when_master_did_not_move(repo):
    spec = proposed()
    outcome = cc.merge(cc.enrich(spec)[1])
    assert "merged" in outcome and "passed" in outcome, "merge reports the checks it ran"
    assert git(repo, "rev-parse", "master").strip() == spec["commit"]
    assert not git(repo, "branch", "--list", spec["branch"]).strip()
    assert (repo / "agent" / "runtime.py").read_text(encoding="utf-8").strip() == "VALUE = 2"
    assert not (cc.STAGING_DIR / "tweak").exists(), "spent staging is cleared"


def test_merge_onto_a_moved_master_replays_and_retests(repo):
    spec = proposed()
    (repo / "agent" / "core" / "brain.py").write_text("def think():\n    return 'new'\n",
                                                      encoding="utf-8")
    commit_all(repo, "master moved meanwhile")
    moved = git(repo, "rev-parse", "master").strip()
    cc.merge(cc.enrich(spec)[1])
    assert git(repo, "rev-parse", "master~1").strip() == moved, "replayed on top, linear"
    assert "'new'" in (repo / "agent" / "core" / "brain.py").read_text(encoding="utf-8")
    assert "VALUE = 2" in (repo / "agent" / "runtime.py").read_text(encoding="utf-8")


def _commit_during_checks(repo, monkeypatch, times: int) -> list[str]:
    """Make something else commit to master while the checks run, `times` times."""
    real, seen = cc._run_checks, []

    def checks(tree):
        seen.append(git(tree, "rev-parse", "HEAD").strip())
        if len(seen) <= times:
            (repo / "agent" / "core" / "brain.py").write_text(
                f"def think():\n    return 'note {len(seen)}'\n", encoding="utf-8")
            commit_all(repo, f"a skill switched on meanwhile ({len(seen)})")
        return real(tree)

    monkeypatch.setattr(cc, "_run_checks", checks)
    return seen


def test_master_moving_while_the_checks_run_does_not_lose_an_approved_change(repo, monkeypatch):
    """2026-11-29: the owner approved a code change and, 30 seconds later, a skill. The skill's
    commit landed while the suite ran, and the approved, passing change was dropped."""
    spec = proposed()
    seen = _commit_during_checks(repo, monkeypatch, times=1)
    outcome = cc.merge(cc.enrich(spec)[1])
    assert "merged" in outcome and len(seen) == 2, "tested again on the master that moved"
    assert git(repo, "rev-parse", "master").strip() == seen[1], "what was tested is what landed"
    assert "note 1" in (repo / "agent" / "core" / "brain.py").read_text(encoding="utf-8")
    assert "VALUE = 2" in (repo / "agent" / "runtime.py").read_text(encoding="utf-8")
    assert git(repo, "log", "--oneline").count("\n") == 3, "linear: init, the skill, the change"


def test_a_master_that_never_holds_still_merges_nothing_and_keeps_the_branch(repo, monkeypatch):
    spec = proposed()
    seen = _commit_during_checks(repo, monkeypatch, times=99)
    with pytest.raises(cc.CodeChangeError, match="propose it again unchanged"):
        cc.merge(cc.enrich(spec)[1])
    assert len(seen) == cc.MERGE_ATTEMPTS
    assert "VALUE = 1" in (repo / "agent" / "runtime.py").read_text(encoding="utf-8")
    assert git(repo, "branch", "--list", spec["branch"]).strip(), "the approved branch is kept"
    assert (cc.STAGING_DIR / "tweak").exists()


@pytest.mark.parametrize("moved", [False, True])
def test_the_boot_watchdog_can_undo_a_merged_change(repo, moved):
    """supervisor.py reverts HEAD with a plain `git revert` when HEAD starts with
    'self-change(' and Fred fails to boot three times; a merge commit would defeat it."""
    spec = proposed()
    if moved:
        (repo / "agent" / "core" / "brain.py").write_text("x = 1\n", encoding="utf-8")
        commit_all(repo, "master moved meanwhile")
    cc.merge(cc.enrich(spec)[1])
    assert git(repo, "log", "-1", "--format=%s").startswith("self-change(")
    assert len(git(repo, "rev-list", "--parents", "-n", "1", "HEAD").split()) == 2, "no merge"
    git(repo, "-c", "user.name=t", "-c", "user.email=t@t", "revert", "--no-edit", "HEAD")
    assert (repo / "agent" / "runtime.py").read_text(encoding="utf-8").strip() == "VALUE = 1"


def test_merge_refuses_a_commit_that_was_not_approved(repo):
    spec = proposed()
    frozen = cc.enrich(spec)[1]
    frozen["commit"] = "0" * 40
    with pytest.raises(cc.CodeChangeError, match="no longer points"):
        cc.merge(frozen)
    assert git(repo, "rev-parse", "master").strip() == spec["base"]


def test_a_refused_branch_is_dropped_and_restart_is_requested(repo):
    spec = proposed()
    cc.drop_branch(spec["branch"])
    assert not git(repo, "branch", "--list", spec["branch"]).strip()
    cc.drop_branch("master")                    # not a fred/ branch: ignored
    assert git(repo, "rev-parse", "--verify", "master").strip()
    cc.request_restart()
    assert cc.RESTART_FILE.is_file()


# ------------------------------------------------------------------ wiring
def test_runtime_wires_the_kind_end_to_end():
    src = (ROOT / "agent" / "runtime.py").read_text(encoding="utf-8")
    # What an approved code change does (a red run reaches Fred's journal, a merge asks
    # for a restart once he has finished answering, a refusal drops the branch) is run in
    # tests/test_executors_and_jobs.py. Here: that the gate is given those executors.
    assert "Broker(journal.conn, send_card, actions.table(), enrichers=actions.enrichers()," in src
    assert "on_denied=actions.on_denied" in src and "reviewer=actions.review" in src
    assert "pre_message=chat_handler.pre_message" in src, \
        "Telegram shows every message to the gate first"
    # the gate before the brain, the pipe without a card, and failing closed are run in
    # tests/test_chat_handler.py
    assert "busy=lambda: brain.busy or telegram.busy or broker.busy" in src
    assert "actions.take_back_interrupted(broker.fail_interrupted())" in src
    assert "dev_score.summary(journal.conn)" in src


def test_deny_with_a_reason_is_recognised():
    from agent.core.approval import read_intent
    intent = read_intent("DENY 1a2b3c4d too risky for now", {"1a2b3c4d"})
    assert intent.verdict == "deny" and intent.ids == ("1a2b3c4d",)
    assert intent.rest == "too risky for now"
    assert read_intent("deny 1a2b3c4d", {"1a2b3c4d"}).rest == ""


def test_the_tools_reach_chat_and_free_wakings():
    from agent.core.companion_tools import WRITE_TOOL_NAMES
    assert "mcp__companion__stage_code_change" in WRITE_TOOL_NAMES
    assert "mcp__companion__close_queue_item" in WRITE_TOOL_NAMES


def test_proposals_are_built_here_not_taken_from_fred():
    """Fred supplies slug, title and why; branch and commit must never come from it."""
    src = (ROOT / "agent" / "core" / "companion_tools.py").read_text(encoding="utf-8")
    prep = src.split("async def _prepare_code_change", 1)[1].split("return spec", 1)[0]
    assert "code_change.prepare" in prep and 'payload.get("branch"' not in prep


# ------------------------------------------------------------------ audit round 4
def test_a_staged_file_written_after_private_reading_is_not_proposed(repo, monkeypatch, tmp_path):
    """A marked waking wrote into the staging folder with write_file; a later, clean one
    proposed it, and the text became a commit, a review file and a card."""
    import json

    from agent.core import pc_tools
    cc.stage("tweak", "create", "tests/test_tweak.py", new=TEST_TWO)
    staged = (cc.STAGING_DIR / "tweak" / "files" / "tests" / "test_tweak.py").resolve()
    assert staged.is_file()
    listed = tmp_path / "private_files.json"
    monkeypatch.setattr(pc_tools, "PRIVATE_FILES", listed)
    cc.prepare("tweak", "Add the second test", "so that the new test shows the change works")
    cc.stage("again", "create", "tests/test_again.py", new=TEST_TWO)
    marked = (cc.STAGING_DIR / "again" / "files" / "tests" / "test_again.py").resolve()
    listed.write_text(json.dumps([str(marked).lower()]), encoding="utf-8")
    with pytest.raises(cc.CodeChangeError, match="outside your project folders"):
        cc.prepare("again", "Add the third test", "so that the new test shows the change works")
