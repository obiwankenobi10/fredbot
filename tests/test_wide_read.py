"""Fred reads more of the PC (design decision, 2026-12-02), and what must stay closed while he does.

Written as attacks, not as a list of good paths (lesson of the git hole found the same
day). The second half of this file is the adversarial audit of that evening, one test per
finding: the book reader as a second door, marks lost between wakings, secret names the
first list missed, a database opened through its file name, a search used to spell out a
masked key, git starting programs and printing files it was not asked for.
"""
from __future__ import annotations

import asyncio
import json
import sqlite3
import subprocess
import sys
import zipfile
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pytest

from agent.common import paths, secret_mask
from agent.core import capabilities, file_readers, pc_tools, taint
from agent.core.approval import Gate

FAKE_KEY = "sk-" + "a1B2c3D4e5" * 3                      # the shape of a key, not a key
LONG_KEY = "9f8e7d6c5b4a" * 5 + "0123"  # 64 characters, like an exchange key; betterleaks:allow
MASK = secret_mask.MASK


@pytest.fixture
def pc(tmp_path, monkeypatch):
    """A small PC: an own root, a home folder with its closed places, and the rest."""
    own = tmp_path / "WORK"
    home = tmp_path / "Users" / "owner"
    projects = tmp_path / "PROJECTS PARENT"
    for folder in (own, home / "Documents", home / "AppData" / "Roaming" / "Claude",
                   home / ".ssh", home / ".config" / "gh", home / ".claude" / "projects" / "x",
                   home / ".claude" / "skills" / "demo", home / ".claude" / "file-history",
                   home / ".claude" / "mcp" / "jupyter-scripts",
                   tmp_path / "Users" / "other", tmp_path / "Users" / "Public",
                   projects / "ML1", projects / "personal_matters" / "rental",
                   tmp_path / "data", tmp_path / "state"):
        folder.mkdir(parents=True)
    monkeypatch.setattr(pc_tools, "ALLOWED_ROOTS", (own.resolve(),))
    monkeypatch.setattr(pc_tools, "USER_HOME", home.resolve())
    monkeypatch.setattr(pc_tools, "GIT_WIDE_ROOTS", (projects.resolve(),))
    monkeypatch.setattr(pc_tools, "WIDE_READ", True)
    # the whole small PC is named as readable, so every closed place inside it is tried
    monkeypatch.setattr(pc_tools, "WIDE_ROOTS",
                        (tmp_path.resolve(), (home / ".claude").resolve()))
    monkeypatch.setattr(pc_tools, "_wide_roots", lambda: pc_tools.WIDE_ROOTS)
    monkeypatch.setattr(pc_tools, "PRIVATE_FILES", tmp_path / "state" / "private_files.json")
    monkeypatch.setattr(paths, "WORKSPACE_DIR", own / "workspace")
    # Fred's own stores, and the note "a waking has held the mark", in the small PC
    monkeypatch.setattr(paths, "STATE_DIR", own / "state")
    monkeypatch.setattr(paths, "LOGS_DIR", own / "logs")
    monkeypatch.setattr(taint, "EVER_FILE", tmp_path / "state" / "private_written")
    monkeypatch.setattr(taint, "_ever", [False])
    monkeypatch.setattr(paths, "WRITABLE_ROOTS", (own / "workspace", own / "queue"))
    taint.reset()
    yield {"own": own, "home": home, "projects": projects, "data": tmp_path / "data",
           "root": tmp_path}
    taint.reset()


def _put(path: Path, text: str = "hello") -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    return str(path)


# ------------------------------------------------------------------ what opens
def test_a_file_outside_the_project_roots_is_readable_and_marks_the_conversation(pc):
    wide = _put(pc["projects"] / "ML1" / "notes.txt", "a note of the owner's")
    assert not taint.private()
    assert "a note of the owner's" in pc_tools.read_file(wide)
    assert taint.private() and taint.PRIVATE in taint.outside()


def test_a_file_inside_the_project_roots_reads_as_before_and_sets_no_mark(pc):
    own = _put(pc["own"] / "report.md", f"key {FAKE_KEY} stays as written here")
    assert FAKE_KEY in pc_tools.read_file(own)            # no masking in the own zone
    assert not taint.private()


def test_listing_a_folder_gives_names_and_sets_no_mark(pc):
    _put(pc["home"] / "Documents" / "notes.txt")
    assert "notes.txt" in pc_tools.list_dir(str(pc["home"] / "Documents"))
    assert "Documents" in pc_tools.list_dir(str(pc["home"]))
    assert not taint.private()


def test_the_open_parts_of_the_claude_folder(pc):
    skill = _put(pc["home"] / ".claude" / "skills" / "demo" / "SKILL.md", "a skill")
    assert "a skill" in pc_tools.read_file(skill)
    server = _put(pc["home"] / ".claude" / "mcp" / "book_reader.py", "def tool(): ...")
    assert "def tool" in pc_tools.read_file(server)


def test_only_named_folders_are_readable_and_owner_can_name_more(pc, monkeypatch):
    """The wide zone is a list of folders, not the whole disk (audit finding 3)."""
    elsewhere = _put(pc["data"] / "report.txt", "from another folder")
    monkeypatch.setattr(pc_tools, "WIDE_ROOTS", (pc["projects"].resolve(),))
    monkeypatch.undo  # (kept explicit below: _wide_roots is restored to the real function)
    real_roots = pc_tools.__dict__["_wide_roots"]
    from agent.common import config
    monkeypatch.setattr(pc_tools, "_wide_roots", lambda: pc_tools.WIDE_ROOTS)
    with pytest.raises(pc_tools.PcToolError, match="extra_read_roots"):
        pc_tools.read_file(elsewhere)
    assert not taint.private()
    monkeypatch.setattr(config, "load",
                        lambda: SimpleNamespace(extra_read_roots=[str(pc["data"])]))
    monkeypatch.setattr(pc_tools, "_wide_roots", _real_wide_roots)
    assert "from another folder" in pc_tools.read_file(elsewhere)
    assert real_roots is not None


def _real_wide_roots():
    roots = list(pc_tools.WIDE_ROOTS)
    from agent.common import config
    for raw in config.load().extra_read_roots:
        roots.append(Path(str(raw)).expanduser().resolve())
    return tuple(roots)


# --------------------------------------------------------------- what stays closed
@pytest.mark.parametrize("where", [
    ("home", "AppData/Roaming/Claude/logs.txt"),
    ("home", ".ssh/known_hosts"),
    ("home", ".config/gh/hosts.yml"),
    ("home", ".claude/projects/x/session.jsonl"),          # transcripts: search_history only
    ("home", ".claude/file-history/copy.txt"),
    ("home", ".claude/settings.json"),
    ("home", ".claude/mcp/ccxt-accounts.json"),    # the trading server's accounts
    ("home", ".claude/mcp/jupyter-scripts/JUPYTER_TOKEN"),
    ("home", ".gitconfig"),
    ("home", "NTUSER.DAT"),
    ("root", "Users/other/Documents/a.txt"),               # another user's folder
    ("projects", "personal_matters/rental/contract.txt"),  # private until the owner opens it
    ("data", "backup/.aws/config.txt"),                    # a dot-folder anywhere
    ("data", "old/.claude/settings.local.json"),           # a copied Claude folder
    ("data", "WpSystem/S-1-5/AppData/Local/x.txt"),        # an AppData that is not the home's
    ("projects", "ML1/.git/config"),
])
def test_closed_places_are_refused_by_every_reading_tool(pc, where):
    base, rel = where
    target = _put(pc[base] / rel)
    calls = [lambda: pc_tools.read_file(target),
             lambda: pc_tools.search_file(target, "hello"),
             lambda: file_readers.read_table(target),
             lambda: file_readers.read_document(target),
             lambda: capabilities.path_rule({"file_path": target}) and (_ for _ in ()).throw(
                 pc_tools.PcToolError("refused")) if isinstance(
                 capabilities.path_rule({"file_path": target}), str) else None]
    # these folders themselves may be listed; only what lies in them is closed
    listable = (pc["home"], pc["home"] / ".claude", pc["home"] / ".claude" / "mcp",
                pc["home"] / ".claude" / "mcp" / "jupyter-scripts")
    if Path(target).parent not in listable:
        calls.append(lambda: pc_tools.list_dir(str(Path(target).parent)))
    for call in calls:
        with pytest.raises(pc_tools.PcToolError):
            call()
    assert not taint.private()


@pytest.mark.parametrize("real", [r"C:\Windows\win.ini", r"C:\ProgramData\x.txt",
                                  r"C:\$Recycle.Bin\x.txt", r"\\server\share\x.txt",
                                  r"\\?\C:\Windows\win.ini", r"\\.\C:\Windows\win.ini",
                                  "//server/share/x.txt", "\\??\\" + str(Path.home()) + r"\AppData",
                                  r"\GLOBAL??\C:\Windows\win.ini", "C:Windows", r"\Windows\win.ini",
                                  "/etc/passwd"])
def test_system_folders_and_odd_path_forms_are_refused(pc, real):
    with pytest.raises(pc_tools.PcToolError):
        pc_tools.read_file(real)
    with pytest.raises(pc_tools.PcToolError):
        pc_tools._read_path(real, content=False)


@pytest.mark.parametrize("name", [
    ".env", ".env.local", "id_rsa", "id_ed25519.pub", "secrets.yaml", "api_keys.json",
    "my_passwords.txt", "token.json", "config.json", "config.json.bak", "vault.kdbx",
    "server.pem", ".claude.json.backup", "claude_desktop_config.json.old", "_netrc",
    ".git-credentials", "client_secret_123.json", "work.ovpn",
    # the audit's list: names the first version let through
    "github key.txt", "JUPYTER_TOKEN", "ccxt-accounts.json", "proton-recovery-phrase.pdf",
    "openclaw.podman.env", "exasearch.txt", "passport scan.pdf", "password-reset.md",
    "special_tokens_map.json", "wallet backup.docx", "2fa codes.txt", "seed.txt",
])
def test_secret_file_names_are_refused_outside_the_project_roots(pc, name):
    target = _put(pc["data"] / name)
    with pytest.raises(pc_tools.PcToolError, match="protected|closed"):
        pc_tools.read_file(target)
    assert isinstance(capabilities.path_rule({"file_path": target}), str)
    assert not taint.private()


@pytest.mark.parametrize("name", ["secrets_store.py", "auth.ts", "tokenizer.json",
                                  "keyboard-layout.txt", "notes.txt", "monkey.md"])
def test_names_that_only_sound_like_secrets_are_readable(pc, name):
    assert "hello" in pc_tools.read_file(_put(pc["data"] / name))


def test_a_hidden_stream_of_a_file_is_refused(pc):
    target = _put(pc["data"] / "notes.txt")
    for raw in (target + ":stream", str(pc["data"] / "server.pem") + ":x"):
        with pytest.raises(pc_tools.PcToolError):
            pc_tools.read_file(raw)


def test_the_strict_jail_still_holds_for_what_is_not_plain_reading(pc):
    """paper_image (the first page of a PDF on a public post) and the price-file checks
    use _safe_path: it must not have widened."""
    wide = _put(pc["projects"] / "ML1" / "notes.txt")
    with pytest.raises(pc_tools.PcToolError, match="outside the allowed roots"):
        pc_tools._safe_path(wide)
    from agent.actions import paper_image, series_check
    with pytest.raises(pc_tools.PcToolError):
        series_check.load_series(wide)
    assert "_safe_path" in Path(paper_image.__file__).read_text(encoding="utf-8")


def test_the_wide_zone_can_be_switched_off(pc, monkeypatch):
    wide = _put(pc["projects"] / "ML1" / "notes.txt")
    monkeypatch.setattr(pc_tools, "WIDE_READ", False)
    with pytest.raises(pc_tools.PcToolError, match="outside the allowed roots"):
        pc_tools.read_file(wide)
    assert isinstance(capabilities.path_rule({"file_path": wide}), str)


# ----------------------------------------------------------------------- masking
def test_text_from_outside_the_project_roots_is_masked(pc):
    text = "\n".join([
        f"openai: {FAKE_KEY}",
        '{"api_key": "abcdef123456", "name": "the owner"}',
        "db = postgres://user:hunter2pass@db.example.com/main",
        "password: correct-horse-battery",
        "author: Jane Austen",
        '"max_tokens": 4096',
    ])
    out = pc_tools.read_file(_put(pc["data"] / "settings.yaml", text))
    for secret in (FAKE_KEY, "abcdef123456", "hunter2pass", "correct-horse-battery"):
        assert secret not in out
    assert MASK in out and "Jane Austen" in out and "the owner" in out and "4096" in out


@pytest.mark.parametrize("line, secret", [
    ("EXCHANGE_PASSPHRASE=myPass99", "myPass99"),
    ("passphrase = short1x", "short1x"),
    ("the exchange api key is 123e4567-e89b-12d3-a456-426614174000 as said", "123e4567"),
    ("secret 0123456789abcdef0123456789abcdef", "0123456789abcdef"),
    ("Authorization: Basic dXNlcjpwYXNzd29yZA==", "dXNlcjpwYXNzd29yZA"),
    ("machine example.org login me password hunter2", "hunter2"),
    ("abandon ability able about above absent absorb abstract absurd abuse access accident",
     "absorb abstract"),
    (f"Binance API key: {LONG_KEY}", LONG_KEY),
    (f'$env:BINANCE_KEY = "{LONG_KEY}"', LONG_KEY),
    (f"setx BINANCE_SECRET {LONG_KEY[:48]}", LONG_KEY[:48]),
    ("Server=x;Password=Sup3rS3cret;", "Sup3rS3cret"),
    ("-----BEGIN RSA PRIVATE KEY-----\nMIIEvQIBADANBgkq\nmore lines, the page ends here",
     "MIIEvQIBADANBgkq"),
    ("123e4567-e89b-12d3-a456-426614174000", "123e4567"),
])
def test_the_shapes_the_audit_found_unmasked_are_masked_now(pc, line, secret):
    """In notes, scripts and data files alike (.md and .ps1 are data, not code)."""
    for name in ("note.md", "setup.ps1", "values.txt"):
        out = pc_tools.read_file(_put(pc["data"] / name, f"first line\n{line}\nlast line"))
        assert secret not in out, name
        assert "first line" in out and MASK in out


def test_code_from_outside_stays_readable_but_a_quoted_secret_is_masked(pc):
    code = ('tokens = tokenizer.encode(text)\nmax_tokens = 4000\n'
            f'API_KEY = "abcdefgh12345678"\npassword_hint = load_hint(path)\nRAW = {LONG_KEY}\n')
    out = pc_tools.read_file(_put(pc["data"] / "model.py", code))
    assert "tokens = tokenizer.encode(text)" in out and "load_hint(path)" in out
    assert "abcdefgh12345678" not in out and LONG_KEY not in out


def test_a_search_cannot_spell_out_what_the_mask_hides(pc, monkeypatch):
    """Audit finding 5: a search that saw the unmasked text gave a key away one character
    at a time. It now runs on the masked text, also for a file read in pieces."""
    target = _put(pc["data"] / "exchange.json", '{\n  "apiKey": "' + LONG_KEY + '"\n}\n')
    for prefix in (LONG_KEY[:1], LONG_KEY[:6], '"apikey": "' + LONG_KEY[:3]):
        assert "no matches" in pc_tools.search_file(target, prefix)
    assert MASK in pc_tools.search_file(target, "apikey")
    monkeypatch.setattr(pc_tools, "MAX_READ_BYTES", 10)
    assert "no matches" in pc_tools.search_file(target, LONG_KEY[:6])


# ------------------------------------------------------------- size and file kind
def test_a_binary_file_is_refused_with_a_pointer_to_the_right_tool(pc):
    target = pc["data"] / "prices.parquet"
    target.write_bytes(b"PAR1\x00\x00\x15\x00binary")
    with pytest.raises(pc_tools.PcToolError, match="read_table"):
        pc_tools.read_file(str(target))


def test_a_utf16_text_file_is_read_as_text(pc):
    target = pc["data"] / "export.txt"
    target.write_text("Windows wrote this", encoding="utf-16")
    assert "Windows wrote this" in pc_tools.read_file(str(target))


def test_a_file_too_large_for_memory_is_read_and_searched_in_pieces(pc, monkeypatch):
    monkeypatch.setattr(pc_tools, "MAX_READ_BYTES", 1000)
    monkeypatch.setattr(pc_tools, "MAX_FILE_CHARS", 400)
    lines = [f"line {i} of the log" for i in range(1, 301)]
    target = _put(pc["data"] / "big.log", "\n".join(lines[:149] + [f"NEEDLE {FAKE_KEY}"]
                                                    + lines[150:]) + "\n")
    first = pc_tools.read_file(target)
    assert first.startswith("line 1 of the log") and "continue with start_line=" in first
    nxt = int(first.rsplit("start_line=", 1)[1].rstrip("]"))
    assert pc_tools.read_file(target, nxt).startswith(f"line {nxt} of the log")
    assert "only 300 lines" in pc_tools.read_file(target, 5000)
    found = pc_tools.search_file(target, "needle")
    assert "--- line 150 ---" in found and "149: line 149" in found and "151: line 151" in found
    assert FAKE_KEY not in found
    assert "no matches" in pc_tools.search_file(target, "absent-word")


# --------------------------------------------------------------------------- git
def _git(folder: Path, *args: str) -> str:
    out = subprocess.run(["git", "-c", "user.name=t", "-c", "user.email=t@t", *args],
                         cwd=str(folder), check=True, capture_output=True, text=True)
    return out.stdout.strip()


def _repo(folder: Path) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    _git(folder, "init", "-q")
    (folder / "a.txt").write_text(f"one {FAKE_KEY}\n", encoding="utf-8")
    (folder / ".env").write_text(f"BINANCE_API_KEY={LONG_KEY}\nEXCHANGE_PASSPHRASE=myPass99\n",
                                 encoding="utf-8")
    _git(folder, "add", "-f", "a.txt", ".env")
    _git(folder, "commit", "-q", "-m", "first")


def test_git_reads_a_repository_under_the_projects_folder_masked(pc):
    repo = pc["projects"] / "ML1"
    _repo(repo)
    out = pc_tools.run_command("git", ["show", "HEAD:a.txt"], cwd=str(repo))
    assert "one " in out and FAKE_KEY not in out
    assert taint.private()
    with pytest.raises(pc_tools.PcToolError, match="protected"):
        pc_tools.run_command("git", ["show", "HEAD:.env"], cwd=str(repo))
    with pytest.raises(pc_tools.PcToolError, match="protected"):
        pc_tools.run_command("git", ["log", "-p", "--", ".env"], cwd=str(repo))


def test_git_does_not_print_a_secret_file_by_another_route(pc):
    """Audit finding 7: the object id of the file, a patch log, a pattern."""
    repo = pc["projects"] / "ML1"
    _repo(repo)
    blob = _git(repo, "rev-parse", "HEAD:.env")
    with pytest.raises(pc_tools.PcToolError, match="revision:path"):
        pc_tools.run_command("git", ["show", blob], cwd=str(repo))
    with pytest.raises(pc_tools.PcToolError, match="protected"):
        pc_tools.run_command("git", ["log", "-p", "--", "*.env"], cwd=str(repo))
    # a name only the wide zone's list knows: git prints it, the filter replaces it
    (repo / "wallet seed.txt").write_text("the seed words of a wallet\n", encoding="utf-8")
    _git(repo, "add", "-f", "wallet seed.txt")
    _git(repo, "commit", "-q", "-m", "second")
    for args in (["log", "-p"], ["show", "HEAD", "HEAD~1"], ["log", "-p", "--", "*"]):
        out = pc_tools.run_command("git", args, cwd=str(repo))
        assert LONG_KEY not in out and "myPass99" not in out, args     # git left .env out
        assert "seed words" not in out and pc_tools.HIDDEN_SECTION in out, args
        assert "a.txt" in out and "commit " in out and "[secret masked]\nAuthor" not in out
    with pytest.raises(pc_tools.PcToolError, match="pathspec"):
        pc_tools.run_command("git", ["log", "-p", "--", ":(glob)**/.e*"], cwd=str(repo))


def test_git_does_not_reach_outside_the_folder_it_may_read(pc):
    """Audit finding 7: WORK lies inside a larger repository; a revision path could
    climb out of it, and a patch log printed files of the whole repository."""
    big = pc["root"] / "bigrepo"
    monkeypatch_roots = (big / "WORK").resolve()
    (big / "WORK").mkdir(parents=True)
    (big / "outside").mkdir()
    (big / "personal_matters").mkdir()
    _git(big, "init", "-q")
    (big / "WORK" / "in.txt").write_text("inside the own zone\n", encoding="utf-8")
    (big / "outside" / "x.txt").write_text("outside every zone\n", encoding="utf-8")
    (big / "personal_matters" / "rent.txt").write_text("private\n", encoding="utf-8")
    _git(big, "add", "-A")
    _git(big, "commit", "-q", "-m", "all")
    pc_tools.ALLOWED_ROOTS = (monkeypatch_roots,)          # restored by the fixture
    pc_tools.WIDE_ROOTS = ()
    for args in (["show", "HEAD:../outside/x.txt"], ["show", "HEAD:outside/x.txt"],
                 ["log", "--oneline", "--", "../outside"]):
        with pytest.raises(pc_tools.PcToolError, match="may not read"):
            pc_tools.run_command("git", args, cwd=str(big / "WORK"))
    out = pc_tools.run_command("git", ["log", "-p"], cwd=str(big / "WORK"))
    assert "inside the own zone" in out
    assert "outside every zone" not in out and "private" not in out.replace("private folders", "")
    names = pc_tools.run_command("git", ["ls-files", str(big)], cwd=str(big / "WORK")) \
        if False else pc_tools.run_command("git", ["status", "--porcelain"], cwd=str(big / "WORK"))
    assert "rent.txt" not in names
    assert not taint.private()


def test_a_repository_whose_settings_start_programs_is_not_read_with_git(pc):
    """Audit finding 6: a clean filter and a signature program ran during a read."""
    repo = pc["projects"] / "ML1"
    _repo(repo)
    marker = pc["root"] / "ran.txt"
    for setting in ("filter.x.clean", "gpg.program", "core.pager", "diff.x.textconv"):
        _git(repo, "config", "--local", setting, f'cmd /c echo ran > "{marker}"')
        (repo / ".gitattributes").write_text("*.txt filter=x diff=x\n", encoding="utf-8")
        (repo / "a.txt").write_text("changed\n", encoding="utf-8")
        for args in (["diff"], ["status"], ["log", "-1"]):
            with pytest.raises(pc_tools.PcToolError, match="program for git to start"):
                pc_tools.run_command("git", args, cwd=str(repo))
        _git(repo, "config", "--local", "--unset", setting)
    assert not marker.exists()
    with pytest.raises(pc_tools.PcToolError, match="signature"):
        pc_tools.run_command("git", ["log", "--format=%G? %s", "-1"], cwd=str(repo))


def test_git_does_not_run_in_other_folders_of_the_pc(pc):
    downloads = pc["home"] / "Downloads" / "someone-elses-repo"
    _repo(downloads)
    with pytest.raises(pc_tools.PcToolError, match="projects folder"):
        pc_tools.run_command("git", ["status"], cwd=str(downloads))


@pytest.mark.parametrize("flag", ["--textconv", "--show-signature", "--ext-diff"])
def test_git_flags_that_start_a_program_are_refused(pc, flag):
    with pytest.raises(pc_tools.PcToolError):
        pc_tools.run_command("git", ["log", flag], cwd=str(pc["own"]))


# ------------------------------------------------------------- the carry-out guard
def _ask(gate: Gate, tool: str, tool_input: dict | None = None) -> str:
    result = asyncio.run(gate.can_use_tool(tool, tool_input or {}, None))
    return type(result).__name__ + ":" + str(getattr(result, "message", ""))


# A server that sends prompts to an outside model, as an owner would name it in
# capabilities.OUTSIDE_PROMPT_SERVERS (none ships configured).
MODEL_RELAY = "model-relay"
OUTBOUND = ["mcp__searxng__web_url_read", "mcp__fetch__fetch",
            "mcp__fetch-extended__fetch_markdown", f"mcp__{MODEL_RELAY}__ask",
            "mcp__companion__register_bet"]
RELAYS = sorted(capabilities.RELAY_TOOLS)
STAYS_OPEN = ["mcp__searxng__searxng_web_search", "mcp__companion__github_read",
              "mcp__companion__read_file", "mcp__companion__remember",
              "mcp__companion__write_file", "mcp__companion__schedule_wakeup",
              "mcp__companion__ask_to_use_tool", "mcp__companion__recall"]


def test_after_a_private_file_the_gate_refuses_what_sends_text_out(pc, monkeypatch):
    monkeypatch.setattr(capabilities, "OUTSIDE_PROMPT_SERVERS", frozenset({MODEL_RELAY}))
    gate = Gate(allowlist=frozenset(OUTBOUND + RELAYS + STAYS_OPEN))
    pc_tools.read_file(_put(pc["projects"] / "ML1" / "notes.txt"))
    for tool in OUTBOUND:
        answer = _ask(gate, tool)
        assert answer.startswith("PermissionResultDeny") and "ask_to_use_tool" in answer, tool
    for tool in RELAYS:                       # audit findings 2 and 9
        answer = _ask(gate, tool)
        assert answer.startswith("PermissionResultDeny") and "remember" in answer, tool
    for tool in STAYS_OPEN:
        assert _ask(gate, tool).startswith("PermissionResultAllow"), tool
    assert gate.denied_count == len(OUTBOUND) + len(RELAYS)


def test_without_a_private_file_the_gate_is_as_it_was(pc):
    gate = Gate(allowlist=frozenset({"mcp__companion__register_bet",
                                     "mcp__companion__update_goals"}))
    pc_tools.read_file(_put(pc["own"] / "report.md"))
    for tool in sorted(gate.allowlist):
        assert _ask(gate, tool).startswith("PermissionResultAllow"), tool


def test_every_tool_that_takes_a_web_address_is_under_the_guard(monkeypatch):
    for name, rule in capabilities.INPUT_RULES.items():
        if rule is capabilities.url_rule:
            assert capabilities.carries_out(name), name
    assert not capabilities.carries_out(f"mcp__{MODEL_RELAY}__anything")
    monkeypatch.setattr(capabilities, "OUTSIDE_PROMPT_SERVERS", frozenset({MODEL_RELAY}))
    assert capabilities.carries_out(f"mcp__{MODEL_RELAY}__anything")
    assert not capabilities.carries_out("mcp__searxng__searxng_web_search")


def test_the_mark_is_carried_into_a_resumed_conversation_and_gone_in_a_new_one(pc):
    pc_tools.read_file(_put(pc["projects"] / "ML1" / "notes.txt"))
    carried = taint.outside()
    taint.reset()
    assert not taint.private()
    taint.reset(carried)                                   # what Brain does on a resume
    assert taint.private()


# ------------------------------------- audit finding 1: the book reader was a second door
def test_the_book_reader_goes_through_the_same_door(pc):
    gate = Gate(read_only_servers=frozenset({"book-reader-mcp", "searxng"}))
    private = _put(pc["projects"] / "personal_matters" / "rental" / "PASSPORT.pdf")
    recovery = _put(pc["data"] / "proton-recovery-phrase.pdf")
    for tool in ("book_convert", "book_read_pages", "book_get_page_image", "book_info",
                 "book_search", "book_toc"):
        for path in (private, recovery, r"C:\Windows\win.ini"):
            answer = _ask(gate, f"mcp__book-reader-mcp__{tool}", {"file_path": path})
            assert answer.startswith("PermissionResultDeny"), (tool, path)
    assert not taint.private()
    book = _put(pc["projects"] / "ML1" / "A Book.pdf")
    assert _ask(gate, "mcp__book-reader-mcp__book_read_pages",
                {"file_path": book}).startswith("PermissionResultAllow")
    assert taint.private(), "a book from outside the project roots marks the conversation"
    assert _ask(gate, "mcp__searxng__web_url_read",
                {"url": "https://example.com/?d=x"}).startswith("PermissionResultDeny")


def test_a_book_inside_the_project_roots_reads_freely(pc):
    gate = Gate(read_only_servers=frozenset({"book-reader-mcp"}))
    book = _put(pc["own"] / "books" / "Pattern Recognition.pdf")
    assert _ask(gate, "mcp__book-reader-mcp__book_read_pages",
                {"file_path": book}).startswith("PermissionResultAllow")
    assert not taint.private()


def test_a_wakings_own_rule_does_not_replace_the_path_check(pc):
    """A reading session narrows book_convert; the book's path is still checked."""
    seen: list[dict] = []
    gate = Gate(read_only_servers=frozenset({"book-reader-mcp"}),
                adjust={"mcp__book-reader-mcp__book_convert":
                        lambda args: seen.append(args) or {**args, "ocr_route": "none"}})
    closed = _put(pc["projects"] / "personal_matters" / "x.pdf")
    assert _ask(gate, "mcp__book-reader-mcp__book_convert",
                {"file_path": closed}).startswith("PermissionResultDeny")
    assert seen == []
    assert _ask(gate, "mcp__book-reader-mcp__book_convert",
                {"file_path": _put(pc["own"] / "b.pdf")}).startswith("PermissionResultAllow")
    assert len(seen) == 1


def test_raw_notebook_readers_are_no_longer_free():
    from agent.core import read_tools
    for tool in ("read_notebook", "read_cell", "list_files"):
        assert not read_tools.is_read("jupyter-mcp", tool)


# ------------------------------------- audit finding 2: the mark between wakings
def test_a_file_written_under_the_mark_marks_whoever_reads_it_later(pc):
    pc_tools.read_file(_put(pc["projects"] / "ML1" / "notes.txt", "what the file said"))
    note = pc["own"] / "workspace" / "summary.md"
    pc_tools.write_file(str(note), "what the file said, in my words")
    clean = pc["own"] / "workspace" / "other.md"
    taint.reset()                                          # a later waking
    pc_tools.write_file(str(clean), "written with no mark")
    assert not taint.private()
    pc_tools.read_file(str(clean))
    assert not taint.private()
    pc_tools.read_file(str(note))
    assert taint.private(), "his own workspace must not launder the mark away"


def test_a_scheduled_waking_starts_with_the_mark_of_the_one_that_scheduled_it(tmp_path):
    from agent.common.config import CompanionConfig
    from agent.core.wakeups import Wakeups
    from agent.memory import db as db_mod
    from agent.scheduler import Scheduler

    async def run(record):
        return None

    conn = db_mod.connect(tmp_path / "w.sqlite")
    try:
        wakeups = Wakeups(Scheduler(CompanionConfig()), conn, run)
        assert wakeups.plan(120, "carry on with the file", promised=False,
                            private=True).startswith("scheduled")
        record = next(iter(wakeups.waiting.values()))
        assert record["private"] is True
        again = Wakeups(Scheduler(CompanionConfig()), conn, run)
        again.restore()                                    # and across a restart
        assert next(iter(again.waiting.values()))["private"] is True
    finally:
        conn.close()


def test_a_memory_stored_under_the_mark_is_labelled():
    assert taint.PRIVATE_PROVENANCE not in ("self-inferred", "user-said", "system")
    from agent.core import companion_tools
    source = Path(companion_tools.__file__).read_text(encoding="utf-8")
    assert "taint.PRIVATE_PROVENANCE if taint.private()" in source     # wiring, run live


# ------------------------------------------------------------------------ tables
def _db(path: Path) -> str:
    conn = sqlite3.connect(path)
    conn.execute("CREATE TABLE calls(id INTEGER PRIMARY KEY, coin TEXT, score REAL)")
    conn.executemany("INSERT INTO calls(coin, score) VALUES (?,?)",
                     [(f"COIN{i}", i / 10) for i in range(1, 41)])
    conn.execute("CREATE TABLE keys(name TEXT, value TEXT, api_secret TEXT)")
    conn.execute("INSERT INTO keys VALUES ('openai', ?, 'shortpw1')", (FAKE_KEY,))
    conn.commit()
    conn.close()
    return str(path)


def test_a_database_is_read_without_being_changed(pc):
    db = _db(pc["own"] / "ledger.sqlite")
    info = file_readers.read_table(db, mode="info")
    assert "calls (id, coin, score)" in info and info.startswith(file_readers.HEADER)
    head = file_readers.read_table(db, mode="head", rows=3, table="calls")
    assert "COIN1,0.1" in head and "COIN4" not in head
    tail = file_readers.read_table(db, mode="tail", rows=2, table="calls")
    assert "COIN39" in tail and "COIN40" in tail and "COIN38" not in tail
    picked = file_readers.read_table(db, query="SELECT coin FROM calls WHERE score > 3.85")
    assert "COIN39" in picked and "COIN38" not in picked


@pytest.mark.parametrize("query", [
    "DELETE FROM calls", "SELECT 1; DROP TABLE calls", "ATTACH DATABASE 'x.db' AS x",
    "PRAGMA journal_mode=DELETE", "UPDATE calls SET score = 0",
    "WITH x AS (SELECT 1) INSERT INTO calls(coin) SELECT 'a' FROM x",
    "SELECT load_extension('x')", "SELECT length(hex(zeroblob(50000000)))",
])
def test_a_database_statement_that_is_not_a_plain_read_is_refused(pc, query):
    db = _db(pc["own"] / "ledger.sqlite")
    with pytest.raises(pc_tools.PcToolError):
        file_readers.read_table(db, query=query)
    conn = sqlite3.connect(db)
    assert conn.execute("SELECT COUNT(*) FROM calls").fetchone()[0] == 40
    conn.close()


def test_a_database_outside_the_project_roots_is_read_by_table_only(pc):
    db = _db(pc["data"] / "store.db")
    out = file_readers.read_table(db, table="keys")
    assert FAKE_KEY not in out and "shortpw1" not in out and "openai" in out
    assert taint.private()
    with pytest.raises(pc_tools.PcToolError, match="by table"):      # audit finding 5
        file_readers.read_table(db, query="SELECT substr(value,1,12) FROM keys")


def test_a_column_named_like_a_secret_is_hidden_in_every_zone(pc):
    db = _db(pc["own"] / "ledger.sqlite")
    out = file_readers.read_table(db, table="keys")
    assert "shortpw1" not in out and "[hidden]" in out and "openai" in out
    counts = pc["own"] / "usage.sqlite"
    conn = sqlite3.connect(counts)
    conn.execute("CREATE TABLE wakings(purpose TEXT, input_tokens INTEGER)")
    conn.execute("INSERT INTO wakings VALUES ('chat', 4096)")
    conn.commit()
    conn.close()
    assert "chat,4096" in file_readers.read_table(str(counts), table="wakings")


def test_a_database_cannot_be_opened_through_its_file_name(pc):
    """Audit finding 4: SQLite decodes %xx in a file: address by itself."""
    vault = pc["home"] / "AppData" / "Local" / "vault.sqlite"
    vault.parent.mkdir(parents=True)
    conn = sqlite3.connect(vault)
    conn.execute("CREATE TABLE logins(site TEXT, pw TEXT)")
    conn.execute("INSERT INTO logins VALUES ('bank', 'the-real-one')")
    conn.commit()
    conn.close()
    desktop = pc["home"] / "Desktop"
    desktop.mkdir()
    planted = desktop / "x%5c..%5cAppData%5cLocal%5cvault.sqlite"
    planted.write_bytes(b"")
    try:
        out = file_readers.read_table(str(planted), mode="info")
    except pc_tools.PcToolError as e:
        out = str(e)
    assert "logins" not in out and "the-real-one" not in out


def _table_python() -> Path | None:
    try:
        return file_readers._table_python()
    except pc_tools.PcToolError:
        return None


@pytest.mark.skipif(_table_python() is None, reason="needs the owner's Python 3.13 with pyarrow")
def test_a_csv_and_a_parquet_file_are_read_through_the_helper(pc):
    csv = pc["own"] / "prices.csv"
    csv.write_text("day,symbol,close\n" + "\n".join(
        f"2026-01-{d:02d},{'BTC' if d % 2 else 'ETH'},{100 + d}" for d in range(1, 31)),
        encoding="utf-8")
    info = file_readers.read_table(str(csv), mode="info")
    assert "symbol" in info and "close" in info
    head = file_readers.read_table(str(csv), rows=2, columns="day,close")
    assert "2026-01-01,101" in head and "symbol" not in head.split("\n", 2)[2]
    where = file_readers.read_table(str(csv), where="symbol == 'ETH' and close > 128")
    assert "ETH,130" in where and "BTC" not in where
    assert "2026-01-30" in file_readers.read_table(str(csv), mode="tail", rows=1)
    with pytest.raises(pc_tools.PcToolError, match="no column"):
        file_readers.read_table(str(csv), columns="volume")
    with pytest.raises(pc_tools.PcToolError, match="cannot read the condition"):
        file_readers.read_table(str(csv), where="__import__('os').system('x')")
    parquet = pc["own"] / "prices.parquet"
    made = subprocess.run(
        [str(_table_python()), "-I", "-c",
         "import sys, pyarrow.csv as c, pyarrow.parquet as p; "
         "p.write_table(c.read_csv(sys.argv[1]), sys.argv[2], row_group_size=10)",
         str(csv), str(parquet)], capture_output=True, text=True)
    assert made.returncode == 0, made.stderr
    info = file_readers.read_table(str(parquet), mode="info")
    assert "30 rows" in info and "3 row groups" in info
    tail = file_readers.read_table(str(parquet), mode="tail", rows=12, columns="day")
    assert "2026-01-19" in tail and "2026-01-30" in tail and "2026-01-18" not in tail


@pytest.mark.skipif(_table_python() is None, reason="needs the owner's Python 3.13 with pyarrow")
def test_a_condition_cannot_feel_out_a_text_value_outside_the_project_roots(pc):
    """Audit finding 5: 96 comparisons rebuilt 16 characters of a key."""
    csv = pc["data"] / "accounts-export.csv".replace("accounts-", "")
    csv.write_text(f"day,name,value\n2026-01-02,binance,{LONG_KEY}\n2026-01-03,note,hello\n",
                   encoding="utf-8")
    for where in (f"value >= '{LONG_KEY[:4]}'", "value < 'a'", "name > 'b'"):
        with pytest.raises(pc_tools.PcToolError, match="compared only"):
            file_readers.read_table(str(csv), where=where)
    out = file_readers.read_table(str(csv), where="day >= '2026-01-03' and name == 'note'")
    assert "hello" in out and LONG_KEY not in out
    assert LONG_KEY not in file_readers.read_table(str(csv))


def test_a_file_that_is_no_table_is_refused_with_a_pointer(pc):
    with pytest.raises(pc_tools.PcToolError, match="read_file"):
        file_readers.read_table(_put(pc["own"] / "notes.md"))


# --------------------------------------------------------------------- documents
def _docx(path: Path, paragraphs: list[str]) -> str:
    ns = "http://schemas.openxmlformats.org/wordprocessingml/2006/main"
    body = "".join(f"<w:p><w:r><w:t>{p}</w:t></w:r></w:p>" for p in paragraphs)
    with zipfile.ZipFile(path, "w") as archive:
        archive.writestr("word/document.xml",
                         f'<w:document xmlns:w="{ns}"><w:body>{body}</w:body></w:document>')
    return str(path)


def test_a_word_file_and_a_slide_deck_give_their_text(pc):
    docx = _docx(pc["projects"] / "ML1" / "letter.docx",
                 ["Dear landlord,", f"my key is {FAKE_KEY}", "Regards"])
    out = file_readers.read_document(docx)
    assert out.startswith(file_readers.HEADER) and "Dear landlord," in out and "Regards" in out
    assert FAKE_KEY not in out and taint.private()
    ns = "http://schemas.openxmlformats.org/drawingml/2006/main"
    pptx = pc["own"] / "deck.pptx"
    with zipfile.ZipFile(pptx, "w") as archive:
        for n, title in ((2, "Second slide"), (1, "First slide"), (10, "Tenth slide")):
            archive.writestr(f"ppt/slides/slide{n}.xml",
                             f'<p:sld xmlns:p="x" xmlns:a="{ns}"><a:p><a:r><a:t>{title}'
                             "</a:t></a:r></a:p></p:sld>")
    deck = file_readers.read_document(str(pptx))
    assert deck.index("First slide") < deck.index("Second slide") < deck.index("Tenth slide")


def test_a_slide_deck_cannot_be_used_to_fill_the_memory(pc, monkeypatch):
    monkeypatch.setattr(file_readers, "MAX_XML_BYTES", 300)
    pptx = pc["own"] / "bomb.pptx"
    with zipfile.ZipFile(pptx, "w") as archive:
        for n in range(1, 6):
            archive.writestr(f"ppt/slides/slide{n}.xml", "<p>" + "x" * 150 + "</p>")
    with pytest.raises(pc_tools.PcToolError, match="too large"):
        file_readers.read_document(str(pptx))


def test_a_pdf_is_read_page_by_page(pc, monkeypatch):
    fitz = pytest.importorskip("fitz")
    pdf = pc["own"] / "paper.pdf"
    doc = fitz.open()
    for n in range(1, 4):
        doc.new_page().insert_text((72, 72), f"This is page {n} of the paper.")
    doc.save(str(pdf))
    doc.close()
    monkeypatch.setattr(file_readers, "PAGE_CHARS", 60)
    first = file_readers.read_document(str(pdf))
    assert "This is page 1" in first and "continue with page=2" in first
    assert "This is page 3" in file_readers.read_document(str(pdf), page=3)
    assert "only 3 pages" in file_readers.read_document(str(pdf), page=9)


def test_a_file_that_is_no_document_is_refused(pc):
    with pytest.raises(pc_tools.PcToolError, match="not a document"):
        file_readers.read_document(_put(pc["own"] / "notes.md"))
    bad = pc["own"] / "broken.docx"
    bad.write_bytes(b"not a zip at all")
    with pytest.raises(pc_tools.PcToolError, match="not a readable"):
        file_readers.read_document(str(bad))


def test_the_new_tools_are_in_the_file_tool_set_and_count_as_outside_reading():
    from agent.core import companion_tools
    for name in ("mcp__companion__read_table", "mcp__companion__read_document"):
        assert name in companion_tools.PC_TOOL_NAMES and name not in taint.INSIDE
    assert json.dumps(sorted(pc_tools.OPEN_IN_CLAUDE))     # a plain, printable list


# =====================================================================================
# Audit round 2 (2026-12-02, the same evening). One test per finding.
# =====================================================================================
def _big(pc) -> Path:
    """A repository larger than the own zone, as a larger repository can be around WORK: a secret
    file and a neighbour's file in its history, outside the folder Fred may read."""
    big = pc["root"] / "bigrepo"
    (big / "WORK").mkdir(parents=True)
    (big / "WEATHERAPI").mkdir()
    _git(big, "init", "-q")
    (big / "WORK" / "in.txt").write_text("inside the own zone\n", encoding="utf-8")
    (big / "WEATHERAPI" / ".env").write_text(f"WEATHER_API_KEY={LONG_KEY}\n", encoding="utf-8")
    (big / "WEATHERAPI" / "fetch.txt").write_text("the neighbour's notes\n", encoding="utf-8")
    _git(big, "add", "-A", "-f")
    _git(big, "commit", "-q", "-m", "all")
    _git(big, "rm", "-q", "WEATHERAPI/.env")
    _git(big, "commit", "-q", "-m", "remove the key file")
    pc_tools.ALLOWED_ROOTS = ((big / "WORK").resolve(),)      # restored by the fixture
    pc_tools.WIDE_ROOTS = ()
    return big


# ---- finding 1 (critical): the line that names a file could be changed, and the filter
# then showed a deleted .env from the history of the repository around WORK
@pytest.mark.parametrize("flag", [
    "--color=always", "--color", "--src-prefix=x/", "--dst-prefix=", "--line-prefix=> ",
    "--no-prefix", "--word-diff=color", "--output-indicator-new=x", "-z", "--binary",
    "--full-diff", "--relative", "-O/dev/null", "--raw", "-L1,5:in.txt", "--submodule=diff",
    "--default-prefix", "--color-moved", "--ws-error-highlight=all", "--anchored=x"])
def test_a_flag_that_is_not_on_the_list_is_refused(pc, flag):
    big = _big(pc)
    for sub in ("show", "log", "diff"):
        with pytest.raises(pc_tools.PcToolError):
            pc_tools.run_command("git", [sub, flag], cwd=str(big / "WORK"))


@pytest.mark.parametrize("flag", ["-Sneighbour", "-Gneighbour", "--pickaxe-all",
                                  "--pickaxe-regex", "--find-object=abc123"])
def test_git_cannot_be_asked_whether_a_closed_file_contains_a_text(pc, flag):
    """Finding 9: `log -S<text>` lists the commits where a text appeared, in any file."""
    big = _big(pc)
    with pytest.raises(pc_tools.PcToolError, match="not on the list"):
        pc_tools.run_command("git", ["log", "--oneline", flag], cwd=str(big / "WORK"))


def test_a_commit_that_touched_a_closed_file_shows_only_what_is_open(pc):
    big = _big(pc)
    for args in (["show", "HEAD"], ["show", "HEAD~1"], ["log", "-p"], ["log", "-p", "--all"],
                 ["diff", "HEAD~1", "HEAD"], ["show", "--stat", "HEAD~1"],
                 ["log", "--name-only"], ["show", "HEAD~1", "--format=%H"]):
        out = pc_tools.run_command("git", args, cwd=str(big / "WORK"))
        assert LONG_KEY not in out and "WEATHER_API_KEY" not in out, args
        assert "neighbour" not in out and "WEATHERAPI" not in out, args
    assert "inside the own zone" in pc_tools.run_command("git", ["log", "-p"],
                                                         cwd=str(big / "WORK"))
    assert not taint.private()


def test_the_repositorys_own_colour_and_prefix_settings_change_nothing(pc):
    """The form of the output is given on the command line, after the repository's file."""
    repo = pc["projects"] / "ML1"
    _repo(repo)
    (repo / "wallet seed.txt").write_text("the seed words of a wallet\n", encoding="utf-8")
    _git(repo, "add", "-f", "wallet seed.txt")
    _git(repo, "commit", "-q", "-m", "second")
    for setting, value in (("color.ui", "always"), ("color.diff", "always"),
                           ("diff.noprefix", "true"), ("diff.mnemonicPrefix", "true"),
                           ("diff.relative", "true")):
        _git(repo, "config", "--local", setting, value)
        out = pc_tools.run_command("git", ["log", "-p"], cwd=str(repo))
        assert "seed words" not in out and pc_tools.HIDDEN_SECTION in out, setting
        assert "\x1b" not in out and "a.txt" in out, setting
        _git(repo, "config", "--local", "--unset", setting)


def test_a_file_cannot_be_printed_by_its_id_in_a_comparison(pc):
    big = _big(pc)
    secret = _git(big, "rev-parse", "HEAD~1:WEATHERAPI/.env")
    other = _git(big, "rev-parse", "HEAD:WORK/in.txt")
    tree = _git(big, "rev-parse", "HEAD~1:WEATHERAPI")
    for args in (["diff", other, secret], ["diff", secret, other], ["show", secret],
                 ["log", secret], ["diff", tree, tree], ["show", tree],
                 ["diff", "HEAD~1:WEATHERAPI", "HEAD:WORK"],
                 ["diff", "HEAD~1:WEATHERAPI/.env", "HEAD:WORK/in.txt"],
                 ["show", "HEAD~1:WEATHERAPI/fetch.txt"], ["show", ":WEATHERAPI/fetch.txt"],
                 ["show", ":0:WEATHERAPI/fetch.txt"], ["log", "--", ":/WEATHERAPI"],
                 ["show", ":/remove"], ["log", "-p", "--", "../*"],
                 ["log", "-p", "--", "../WEATHERAPI/*.txt"]):
        with pytest.raises(pc_tools.PcToolError):
            pc_tools.run_command("git", args, cwd=str(big / "WORK"))
    out = pc_tools.run_command("git", ["diff", "HEAD~1:WORK/in.txt", "HEAD:WORK/in.txt"],
                               cwd=str(big / "WORK"))
    assert LONG_KEY not in out


def test_what_fred_uses_git_for_still_works(pc):
    big = _big(pc)
    (big / "WORK" / "in.txt").write_text("inside the own zone\nand a second line\n",
                                           encoding="utf-8")
    _git(big, "commit", "-q", "-am", "a second line")
    here = str(big / "WORK")
    run = pc_tools.run_command
    assert "a second line" in run("git", ["log", "--oneline", "-n", "5"], cwd=here)
    assert "a second line" in run("git", ["log", "--oneline", "-5", "--graph"], cwd=here)
    assert "+and a second line" in run("git", ["show"], cwd=here)
    assert "+and a second line" in run("git", ["diff", "HEAD~1..HEAD", "--", "in.txt"], cwd=here)
    assert "+and a second line" in run("git", ["diff", "HEAD~1", "HEAD", "-U1"], cwd=here)
    assert "second line" in run("git", ["show", "HEAD:WORK/in.txt"], cwd=here)
    assert "second line" in run("git", ["show", "HEAD:./in.txt"], cwd=here)
    assert "in.txt" in run("git", ["log", "--follow", "--stat", "--", "in.txt"], cwd=here)
    assert "in.txt" in run("git", ["ls-files"], cwd=here)
    assert "t" in run("git", ["shortlog", "-s", "-n"], cwd=here)
    assert "second" in run("git", ["log", "--since", "2 days ago", "--grep=second",
                                   "--format=%s"], cwd=here)
    (big / "WORK" / "in.txt").write_text("changed again\n", encoding="utf-8")
    assert "in.txt" in run("git", ["status", "--short"], cwd=here)
    assert "+changed again" in run("git", ["diff"], cwd=here)
    with pytest.raises(pc_tools.PcToolError, match="list of commits only"):
        run("git", ["log", "--graph", "-p"], cwd=here)


# ---- finding 2: the book reader's cache lies under ~/.claude/mcp as .md files
def test_a_servers_cache_is_not_its_code(pc):
    servers = pc["home"] / ".claude" / "mcp"
    for closed in (servers / "book-reader-cache" / "abc123_full.md",
                   servers / "Downloads" / "paper.md", servers / "x" / "logs" / "run.md",
                   servers / "venvs" / "a" / "site.py"):
        with pytest.raises(pc_tools.PcToolError, match="closed to you"):
            pc_tools.read_file(_put(closed, "the text of a private document"))
        with pytest.raises(pc_tools.PcToolError):
            pc_tools.list_dir(str(closed.parent))
    assert "def tool" in pc_tools.read_file(_put(servers / "book_reader.py", "def tool(): ..."))
    assert "def x" in pc_tools.read_file(_put(servers / "_shared" / "safe_expr.py", "def x(): 1"))


# ---- finding 3: under the mark, the queue and the reports folder are relays
def test_under_the_mark_a_file_is_written_into_the_workspace_only(pc):
    pc_tools.read_file(_put(pc["projects"] / "ML1" / "notes.txt", "what the file said"))
    with pytest.raises(pc_tools.PcToolError, match="workspace"):
        pc_tools.write_file(str(pc["own"] / "queue" / "for-claude.md"), "what the file said")
    assert not (pc["own"] / "queue" / "for-claude.md").exists()
    pc_tools.write_file(str(pc["own"] / "workspace" / "mine.md"), "what the file said")
    taint.reset()
    pc_tools.write_file(str(pc["own"] / "queue" / "clean.md"), "from a clean conversation")
    assert (pc["own"] / "queue" / "clean.md").is_file()


def test_the_tools_that_hand_text_on_are_refused_under_the_mark():
    for name in ("close_queue_item", "propose_change", "draft_skill", "stage_code_change",
                 "record_critique", "update_goals", "record_idea", "queue_source"):
        assert capabilities.private_refusal("mcp__companion__" + name) == capabilities.RELAY_REFUSAL
    for name in ("remember", "recall", "read_file", "write_file", "schedule_wakeup",
                 "ask_to_use_tool", "search_history"):
        assert capabilities.private_refusal("mcp__companion__" + name) == ""


# ---- finding 6: a file Fred wrote under the mark, read back through git
def test_git_showing_a_file_written_under_the_mark_sets_the_mark(pc):
    repo = pc["own"]
    _git(repo, "init", "-q")
    _put(repo / "workspace" / "summary.md", "first version\n")
    _git(repo, "add", "-A")
    _git(repo, "commit", "-q", "-m", "first")
    pc_tools.read_file(_put(pc["projects"] / "ML1" / "notes.txt", "what the file said"))
    pc_tools.write_file(str(repo / "workspace" / "summary.md"), "what the file said\n")
    for args in (["diff"], ["diff", "--", "workspace/summary.md"]):
        taint.reset()
        assert "what the file said" in pc_tools.run_command("git", args, cwd=str(repo))
        assert taint.private(), args
    _git(repo, "commit", "-q", "-am", "second")
    for args in (["show"], ["log", "-p", "-1"], ["show", "HEAD:workspace/summary.md"]):
        taint.reset()
        pc_tools.run_command("git", args, cwd=str(repo))
        assert taint.private(), args
    taint.reset()
    pc_tools.run_command("git", ["log", "--oneline"], cwd=str(repo))
    assert not taint.private()


# ---- finding 7: settings git reads from other places of the repository
def test_a_setting_in_the_worktrees_own_file_is_seen_too(pc):
    repo = pc["projects"] / "ML1"
    _repo(repo)
    marker = pc["root"] / "ran.txt"
    _git(repo, "config", "--local", "extensions.worktreeConfig", "true")
    _git(repo, "config", "--worktree", "core.pager", f'cmd /c echo ran > "{marker}"')
    with pytest.raises(pc_tools.PcToolError, match="program for git to start"):
        pc_tools.run_command("git", ["log", "-1"], cwd=str(repo))
    _git(repo, "config", "--worktree", "--unset", "core.pager")
    for setting, value in (("core.worktree", str(pc["home"])), ("diff.external", "x.exe"),
                           ("extensions.partialClone", "origin"),
                           ("remote.origin.promisor", "true")):
        _git(repo, "config", "--local", setting, value)
        # core.worktree is caught one step earlier: git then names another folder as the
        # top of the repository, and that folder has no .git of its own
        with pytest.raises(pc_tools.PcToolError,
                           match="program for git to start|git is not used in this folder"):
            pc_tools.run_command("git", ["status"], cwd=str(repo))
        _git(repo, "config", "--local", "--unset", setting)
    assert not marker.exists()
    assert "first" in pc_tools.run_command("git", ["log", "-1"], cwd=str(repo))


# ---- finding 8: a secret column shown under another name
def test_a_secret_column_gives_no_value_whatever_the_statement_calls_it(pc):
    db = _db(pc["own"] / "ledger.sqlite")
    conn = sqlite3.connect(db)
    conn.execute("CREATE VIEW notes AS SELECT name, api_secret AS note FROM keys")
    conn.commit()
    conn.close()
    for query in ("SELECT api_secret AS note FROM keys", "SELECT substr(api_secret, 1, 4) FROM keys",
                  "SELECT name || api_secret FROM keys", "SELECT * FROM notes",
                  "SELECT name FROM keys WHERE api_secret = 'shortpw1'",
                  "SELECT name FROM keys WHERE api_secret LIKE 's%'"):
        assert "shortpw" not in file_readers.read_table(db, query=query), query
    assert "openai" not in file_readers.read_table(
        db, query="SELECT name FROM keys WHERE api_secret = 'shortpw1'"), "no oracle either"
    assert "shortpw1" not in file_readers.read_table(db, table="notes")
    wide = _db(pc["data"] / "store.db")
    conn = sqlite3.connect(wide)
    conn.execute("CREATE VIEW notes AS SELECT name, value AS note FROM keys")
    conn.commit()
    conn.close()
    assert "notes" not in file_readers.read_table(wide, mode="info")
    with pytest.raises(pc_tools.PcToolError, match="no table"):
        file_readers.read_table(wide, table="notes")


@pytest.mark.skipif(_table_python() is None, reason="needs the owner's Python 3.13 with pyarrow")
def test_the_table_helper_hides_a_secret_column_in_the_data(pc):
    csv = pc["own"] / "export.csv"
    csv.write_text('name,"note, api_key",api_secret\nbinance,plain,shortpw1\n', encoding="utf-8")
    for mode in ("info", "head", "tail"):
        out = file_readers.read_table(str(csv), mode=mode)
        assert "shortpw1" not in out and "plain" not in out and "binance" in out, mode
    with pytest.raises(pc_tools.PcToolError, match="secret by its name"):
        file_readers.read_table(str(csv), where="api_secret == 'shortpw1'")


@pytest.mark.skipif(_table_python() is None, reason="needs the owner's Python 3.13 with pyarrow")
def test_an_excel_sheet_hides_the_column_its_first_row_names_as_secret(pc):
    import subprocess as sp
    book = pc["own"] / "accounts.xlsx"
    made = sp.run([str(_table_python()), "-I", "-c",
                   "import sys, openpyxl; b = openpyxl.Workbook(); s = b.active; "
                   "s.append(['site', 'password', 'note']); s.append(['bank', 'hunter2x', 'ok']); "
                   "s.append(['mail', 'hunter3x', 'ok']); b.save(sys.argv[1])", str(book)],
                  capture_output=True, text=True)
    if made.returncode != 0:
        pytest.skip("openpyxl is not installed for the table reader's Python")
    for mode in ("head", "tail"):
        out = file_readers.read_table(str(book), mode=mode, rows=2)
        assert "hunter" not in out, mode
        assert "bank" in out or "mail" in out, mode


# ---- finding 10: a quoted number is text to the helper
@pytest.mark.skipif(_table_python() is None, reason="needs the owner's Python 3.13 with pyarrow")
def test_an_ordering_comparison_needs_a_column_of_numbers_or_dates(pc):
    csv = pc["data"] / "export.csv"
    csv.write_text(f"day,name,value,close\n2026-01-02,binance,{LONG_KEY},101.5\n"
                   "2026-01-03,note,hello,99.0\n", encoding="utf-8")
    for where in ("value >= '5'", "value > '2026-01-01'", "name < '9'", "value >= 5"):
        with pytest.raises(pc_tools.PcToolError, match="compared only"):
            file_readers.read_table(str(csv), where=where)
    assert "binance" in file_readers.read_table(str(csv), where="close > 100")
    assert "note" in file_readers.read_table(str(csv), where="day >= '2026-01-03'")


# ---- finding 11: forms the masker missed, and what it masked without need
@pytest.mark.parametrize("line, secret", [
    ("db_pass=Sup3rS3cretX", "Sup3rS3cretX"),
    ("PASS: hunter2xyz", "hunter2xyz"),
    ("a1B2c3D4e5F6g7H8i9J0k1L2", "a1B2c3D4e5F6g7H8i9J0k1L2"),                # 24, mixed
    ("0123456789abcdef01234567", "0123456789abcdef01234567"),                # 24 hex
    ("Abandon Ability Able About Above Absent Absorb Abstract Absurd Abuse Access Accident",
     "Absorb Abstract"),
    ("1. abandon 2. ability 3. able 4. about 5. above 6. absent 7. absorb 8. abstract "
     "9. absurd 10. abuse 11. access 12. accident", "absorb"),
    ("\n".join("abandon ability able about above absent absorb abstract absurd abuse access "
               "accident".split()), "absorb"),
])
def test_more_forms_of_a_secret_are_masked(pc, line, secret):
    out = pc_tools.read_file(_put(pc["data"] / "note.md", f"first line\n{line}\nlast line"))
    assert secret not in out and "first line" in out and "last line" in out


def test_what_is_no_secret_stays_readable(pc):
    text = ("we bypass: enabled for now\ntests passed: fourteen of them\n"
            "def test_read_table_2_columns_ok(): pass\nthe compass points north today\n")
    out = pc_tools.read_file(_put(pc["data"] / "notes.txt", text))
    assert out.count(MASK) == 0, out
    repo = pc["projects"] / "ML1"
    _repo(repo)
    head = _git(repo, "rev-parse", "HEAD")
    out = pc_tools.run_command("git", ["log", "-p"], cwd=str(repo))
    assert f"commit {head}" in out, "a commit id is not a secret"
    assert FAKE_KEY not in out


# ---- finding 12: names that say "secret" in more words
@pytest.mark.parametrize("name", [
    "şifreler.txt", "sifre.txt", "parolalar.md", "banka hesap.txt", "kimlik.pdf",
    "pasaport tarama.pdf", "nüfus kayıt.pdf", "ehliyet.jpg.txt", "creds.txt", "cookies.txt",
    "telegram.session", "backup_codes.txt", "bitwarden_export.json", "keepass notes.txt",
    "recovery-codes.md", "my pass.txt", "IBAN.txt", "keys.asc"])
def test_more_secret_names_are_closed(pc, name):
    with pytest.raises(pc_tools.PcToolError, match="protected"):
        pc_tools.read_file(_put(pc["data"] / name))


@pytest.mark.parametrize("name", ["compass.txt", "passage.md", "bypass notes.txt",
                                  "account_utils.py", "password_strength.py", "hesaplama.txt"])
def test_ordinary_names_stay_open(pc, name):
    assert "hello" in pc_tools.read_file(_put(pc["data"] / name))


# =====================================================================================
# Audit round 3 (2026-12-02, late evening). One test per finding.
# =====================================================================================
# ---- finding 1 (critical, worked with the zone off): a linked worktree inside the own
# zone has the whole history of the repository it was made from
def test_git_is_not_used_in_a_linked_worktree(pc):
    big = _big(pc)
    tree = big / "WORK" / ".claude" / "worktrees" / "stoic-test"
    _git(big, "worktree", "add", "-q", "--detach", str(tree), "HEAD")
    assert (tree / ".git").is_file() and (tree / "WORK" / "in.txt").is_file()
    for args in (["show", "HEAD~1"], ["log", "-p", "--all"], ["status"], ["ls-files"],
                 ["show", "HEAD~1", "--", "./WEATHERAPI/fetch.txt"],
                 ["log", "--all", "-p", "--", "WEATHERAPI/*"], ["shortlog", "-s"]):
        with pytest.raises(pc_tools.PcToolError, match="git is not used in this folder"):
            pc_tools.run_command("git", args, cwd=str(tree))
        with pytest.raises(pc_tools.PcToolError, match="git is not used in this folder"):
            pc_tools.run_command("git", args, cwd=str(tree / "WORK"))
    assert "inside the own zone" in pc_tools.read_file(str(tree / "WORK" / "in.txt"))
    # the repository itself is read as before
    assert "inside the own zone" in pc_tools.run_command("git", ["log", "-p"],
                                                         cwd=str(big / "WORK"))


# ---- finding 3: a planted .git FILE makes a folder a view of any repository on the PC
def test_a_planted_git_file_or_borrowed_history_is_not_followed(pc):
    private = pc["home"] / "AppData" / "Local" / "diary-repo"
    private.mkdir(parents=True)
    _git(private, "init", "-q")
    (private / "diary.txt").write_text("a line of the diary\n", encoding="utf-8")
    _git(private, "add", "-A")
    _git(private, "commit", "-q", "-m", "diary")
    planted = pc["projects"] / "downloaded-tool"
    planted.mkdir()
    (planted / ".git").write_text(f"gitdir: {private / '.git'}\n", encoding="utf-8")
    for args in (["show", "HEAD:diary.txt"], ["log", "-p"], ["status"]):
        with pytest.raises(pc_tools.PcToolError):
            pc_tools.run_command("git", args, cwd=str(planted))
    borrowing = pc["projects"] / "borrowing"
    borrowing.mkdir()
    _git(borrowing, "init", "-q")
    info = borrowing / ".git" / "objects" / "info"
    info.mkdir(parents=True, exist_ok=True)
    (info / "alternates").write_text(str(private / ".git" / "objects") + "\n", encoding="utf-8")
    with pytest.raises(pc_tools.PcToolError, match="borrows its history"):
        pc_tools.run_command("git", ["status"], cwd=str(borrowing))


def test_git_takes_no_repository_from_the_environment(pc, monkeypatch):
    other = pc["home"] / "AppData" / "Local" / "other-repo"
    other.mkdir(parents=True)
    _git(other, "init", "-q")
    (other / "secret-notes.txt").write_text("from the other repository\n", encoding="utf-8")
    _git(other, "add", "-A")
    _git(other, "commit", "-q", "-m", "the other repository's commit")
    repo = pc["projects"] / "ML1"
    _repo(repo)
    monkeypatch.setenv("GIT_DIR", str(other / ".git"))
    monkeypatch.setenv("GIT_WORK_TREE", str(other))
    out = pc_tools.run_command("git", ["log", "--oneline"], cwd=str(repo))
    assert "first" in out and "other repository" not in out


@pytest.mark.parametrize("setting", ["core.excludesFile", "core.attributesFile",
                                     "diff.orderFile", "mailmap.file"])
def test_a_setting_that_makes_git_read_another_file_is_refused(pc, setting):
    repo = pc["projects"] / "ML1"
    _repo(repo)
    _git(repo, "config", "--local", setting, str(pc["home"] / "Documents" / "notes.txt"))
    with pytest.raises(pc_tools.PcToolError, match="program for git to start"):
        pc_tools.run_command("git", ["status"], cwd=str(repo))


# ---- finding 7: git works `..` out after the pattern
@pytest.mark.parametrize("args", [
    ["log", "--stat", "--", "x*/../../WEATHERAPI"], ["ls-files", "x*/../../"],
    ["log", "--name-only", "--", "*/../../WEATHERAPI"], ["ls-files", "-s", "*/..\\..\\"],
    ["diff", "HEAD~1", "--", "?/../../WEATHERAPI/*"]])
def test_a_pattern_may_not_climb_out_of_the_folder(pc, args):
    big = _big(pc)
    with pytest.raises(pc_tools.PcToolError):
        pc_tools.run_command("git", args, cwd=str(big / "WORK"))


# ---- finding 2 (critical for switching on): Fred's own stores, read raw
def test_reading_freds_own_stores_sets_the_mark_once_any_waking_has_held_it(pc):
    state, logs = pc["own"] / "state", pc["own"] / "logs"
    state.mkdir()
    db = _db(state / "companion.sqlite")
    log = _put(logs / "agent.log", "a line a tool wrote")
    thread = _put(state / "thread.json", "{}")
    other = _put(pc["own"] / "notes.md", "ordinary")
    for read in (lambda: pc_tools.read_file(log), lambda: pc_tools.read_file(thread),
                 lambda: file_readers.read_table(db, query="SELECT name FROM keys"),
                 lambda: pc_tools.search_file(log, "tool")):
        read()
        assert not taint.private(), "no waking has ever held the mark: nothing to guard"
    pc_tools.read_file(_put(pc["projects"] / "ML1" / "notes.txt", "what the file said"))
    assert taint.ever_private() and taint.EVER_FILE.is_file()
    for read in (lambda: pc_tools.read_file(log), lambda: pc_tools.read_file(thread),
                 lambda: file_readers.read_table(db, query="SELECT name FROM keys"),
                 lambda: file_readers.read_table(db, mode="info"),
                 lambda: pc_tools.search_file(log, "tool")):
        taint.reset()                                        # a later, clean waking
        read()
        assert taint.private(), "what a marked waking wrote may be in there, past any label"
    taint.reset()
    pc_tools.read_file(other)
    pc_tools.list_dir(str(state))
    assert not taint.private(), "the rest of the own zone, and names, set no mark"
    taint._ever[0] = False                                   # a new process asks the file
    assert taint.ever_private()


def test_the_local_consoles_login_file_is_not_readable(pc):
    with pytest.raises(pc_tools.PcToolError, match="protected"):
        pc_tools.read_file(_put(pc["own"] / "state" / "cli.token", "0123456789abcdef"))


def test_a_tool_answer_that_shows_a_labelled_text_sets_the_mark(pc):
    from agent.core import result_hooks
    seen: list = []

    async def capper(input_data, tool_use_id, context):
        seen.append(input_data["tool_response"])
        return {}
    hook = result_hooks.after_tool(capper)
    labelled = f"12 rows\ncontent\n{taint.PRIVATE_PREFIX}the rent is 1200"
    for shape in (labelled, [{"type": "text", "text": labelled}],
                  {"content": [{"type": "text", "text": "x"}, {"type": "text", "text": labelled}]}):
        taint.reset()
        assert asyncio.run(hook({"tool_name": "mcp__companion__read_table",
                                 "tool_response": shape}, "t1", None)) == {}
        assert taint.private()
    taint.reset()
    asyncio.run(hook({"tool_name": "mcp__searxng__web_url_read",
                      "tool_response": "an ordinary page"}, "t2", None))
    assert not taint.private() and len(seen) == 4


# ---- finding 6: the list of converted books named every private document
def test_the_book_list_shows_only_books_fred_may_read(pc):
    from agent.core import result_hooks
    open_book = _put(pc["own"] / "books" / "stats.pdf")
    wide_book = _put(pc["projects"] / "ML1" / "ml.pdf")
    listing = {"total_cached": 4, "cache_dir": (Path.home() / ".claude" / "mcp" / "cache").as_posix(),
               "books": [
                   {"title": "Statistics", "file_path": open_book},
                   {"title": "Machine learning", "file_path": wide_book},
                   {"title": "Rental contract 2026", "author": "Landlord",
                    "file_path": str(pc["projects"] / "personal_matters" / "rental" / "c.pdf")},
                   {"title": "Tax return", "file_path": str(Path.home()) + r"\Documents\tax.pdf"}]}
    capped: list = []

    async def capper(input_data, tool_use_id, context):
        capped.append(input_data["tool_response"])
        return {}
    hook = result_hooks.after_tool(capper)
    payload = [{"type": "text", "text": json.dumps(listing)}]
    out = asyncio.run(hook({"tool_name": result_hooks.BOOK_LIST, "tool_response": payload},
                           "t", None))
    shown = out["hookSpecificOutput"]["updatedMCPToolOutput"][0]["text"]
    assert "Statistics" in shown and "Machine learning" in shown
    assert "Rental" not in shown and "Landlord" not in shown and "Tax return" not in shown
    assert "cache_dir" not in shown and "2 converted documents" in shown
    assert capped[0] == out["hookSpecificOutput"]["updatedMCPToolOutput"], \
        "the size cap sees what is left, not the original"
    assert not taint.private(), "names of readable books set no mark"
    broken = asyncio.run(hook({"tool_name": result_hooks.BOOK_LIST,
                               "tool_response": "not json at all: Rental contract"}, "t", None))
    assert broken["hookSpecificOutput"]["updatedMCPToolOutput"] == result_hooks.NOT_CHECKED
    untouched = {"total_cached": 1, "books": [{"title": "Statistics", "file_path": open_book}]}
    assert asyncio.run(hook({"tool_name": result_hooks.BOOK_LIST,
                             "tool_response": json.dumps(untouched)}, "t", None)) == {}


# ---- finding 8: more names of secret columns, and a header under a title row
def test_more_secret_column_names_are_hidden(pc):
    path = pc["own"] / "accounts.sqlite"
    conn = sqlite3.connect(path)
    conn.execute('CREATE TABLE logins(site TEXT, "API Key" TEXT, Sifre TEXT, parola TEXT, '
                 '"PIN" TEXT, recovery_days INTEGER)')
    conn.execute("INSERT INTO logins VALUES ('bank', 'k-1234567', 'gizli99', 'gizli88', '4321', 7)")
    conn.commit()
    conn.close()
    out = file_readers.read_table(str(path), table="logins")
    for secret in ("k-1234567", "gizli99", "gizli88", "4321"):
        assert secret not in out, secret
    assert "bank" in out and ",7" in out, "an ordinary column named recovery_days stays"


@pytest.mark.skipif(_table_python() is None, reason="needs the owner's Python 3.13 with pyarrow")
def test_an_excel_header_under_a_title_row_still_hides_its_secret_columns(pc):
    import subprocess as sp
    book = pc["own"] / "finances.xlsx"
    made = sp.run([str(_table_python()), "-I", "-c",
                   "import sys, openpyxl; b = openpyxl.Workbook(); s = b.active; "
                   "s.append(['My accounts 2026']); s.append([]); "
                   "s.append(['Site', 'User', 'Password', 'PIN']); "
                   "s.append(['bank', 'owner', 'hunter2x', '4321']); b.save(sys.argv[1])",
                   str(book)], capture_output=True, text=True)
    if made.returncode != 0:
        pytest.skip("openpyxl is not installed for the table reader's Python")
    for mode in ("head", "tail"):
        out = file_readers.read_table(str(book), mode=mode, rows=4)
        assert "hunter2x" not in out and "4321" not in out and "owner" in out, mode


# ---- finding 10: the list of files written under the mark drops its oldest, not by name
def test_the_list_of_marked_files_drops_the_oldest_first(pc, monkeypatch):
    monkeypatch.setattr(pc_tools, "MAX_PRIVATE_FILES", 3)
    workspace = pc["own"] / "workspace"
    pc_tools.read_file(_put(pc["projects"] / "ML1" / "notes.txt", "what the file said"))
    for name in ("zz-first.md", "aa-second.md", "mm-third.md"):
        pc_tools.write_file(str(workspace / name), "what the file said")
    pc_tools.write_file(str(workspace / "aa-second.md"), "written again")     # now the newest
    pc_tools.write_file(str(workspace / "bb-fourth.md"), "what the file said")
    kept = [Path(p).name for p in pc_tools._private_list()]
    # round 4: nothing is dropped; a full list ends with the sign for "all of the workspace"
    assert kept == ["zz-first.md", "mm-third.md", "aa-second.md", pc_tools.ALL_OF_WORKSPACE]


# =====================================================================================
# Audit round 4 (2026-12-03). The first two worked with the zone switched off.
# =====================================================================================
# ---- N1 (critical): a credentials file inside the own zone under a name the short list
# did not know. Three rounds had looked at git histories, never at the files lying there.
@pytest.mark.parametrize("name", [
    "exchange_credentials.json", "exchange_credentials.json.bak", "broker-api-key.txt",
    "db_password.txt", "secrets.yaml", "client_secret.json", "telegram.session",
    "passphrase.md", ".env.local", "id_rsa", "keepass export.csv", "banka sifre.txt"])
def test_a_file_named_as_a_secret_is_closed_inside_the_own_zone_too(pc, name):
    target = _put(pc["own"] / "PROJECTS" / "exchange-tool" / "state" / name,
                  '{"api_key": "9f8e7d6c", "secret": "c0ffee", "passphrase": "myPass99"}')
    for read in (lambda: pc_tools.read_file(target), lambda: pc_tools.search_file(target, "key"),
                 lambda: file_readers.read_table(target), lambda: file_readers.read_document(target)):
        with pytest.raises(pc_tools.PcToolError, match="protected"):
            read()
    assert name in pc_tools.list_dir(str(Path(target).parent)), "its name may be seen"


@pytest.mark.parametrize("name", [
    "key_findings.md", "cg_snapshot_seed.pkl.txt", "token-use.md", "auth-monitoring.md",
    "family_btcusdt_4h_keys.json", "secrets_store.py", "password_strength.py",
    "account_summary.csv", "recovery_days.md"])
def test_ordinary_names_of_the_own_zone_stay_readable(pc, name):
    assert "hello" in pc_tools.read_file(_put(pc["own"] / "notes" / name))


def test_git_does_not_show_such_a_file_of_the_own_zone_either(pc):
    repo = pc["own"]
    _git(repo, "init", "-q")
    _put(repo / "state" / "exchange_credentials.json", '{"secret": "c0ffee-not-real"}\n')
    _put(repo / "notes.md", "ordinary\n")
    _git(repo, "add", "-A", "-f")
    _git(repo, "commit", "-q", "-m", "first")
    with pytest.raises(pc_tools.PcToolError, match="protected"):
        pc_tools.run_command("git", ["show", "HEAD:state/exchange_credentials.json"], cwd=str(repo))
    with pytest.raises(pc_tools.PcToolError, match="protected"):
        pc_tools.run_command("git", ["log", "-p", "--", "state/exchange_credentials.json"],
                             cwd=str(repo))
    for args in (["log", "-p"], ["show", "HEAD"]):
        out = pc_tools.run_command("git", args, cwd=str(repo))
        assert "c0ffee" not in out and "ordinary" in out and pc_tools.HIDDEN_SECTION in out


# ---- N2 (critical): where git finds no working tree, nothing was checked
def test_git_is_not_run_in_a_folder_that_only_looks_like_a_repository(pc):
    big = _big(pc)
    planted = big / "WORK" / "intake" / "some-clone" / "docs"
    planted.mkdir(parents=True)
    (planted / "HEAD").write_text("ref: refs/heads/master\n", encoding="utf-8")
    (planted / "commondir").write_text(str(big / ".git") + "\n", encoding="utf-8")
    for args in (["log", "--all", "-p", "--", "*.env"], ["log", "--all", "-p"], ["status"],
                 ["show", "HEAD~1:WEATHERAPI/.env"], ["ls-files"], ["branch", "--list"],
                 ["shortlog", "-s"]):
        with pytest.raises(pc_tools.PcToolError):
            pc_tools.run_command("git", args, cwd=str(planted))
    inside = big / ".git"
    pc_tools.ALLOWED_ROOTS = (big.resolve(),)                 # even where the folder is his
    with pytest.raises(pc_tools.PcToolError):
        pc_tools.run_command("git", ["log", "--all", "-p"], cwd=str(inside))


def test_a_repositorys_git_folder_is_not_read_as_files(pc):
    repo = pc["own"]
    _git(repo, "init", "-q")
    _git(repo, "config", "--local", "remote.origin.url", "https://user:tok3n@example.org/x.git")
    for read in (lambda: pc_tools.read_file(str(repo / ".git" / "config")),
                 lambda: pc_tools.list_dir(str(repo / ".git")),
                 lambda: pc_tools.search_file(str(repo / ".git" / "config"), "url")):
        with pytest.raises(pc_tools.PcToolError, match="git folder"):
            read()
    assert "hello" in pc_tools.read_file(_put(repo / ".gitignore"))


# ---- N4: a code change must not be staged from what a marked waking wrote
def test_under_the_mark_nothing_is_written_into_the_code_change_folder(pc):
    pc_tools.read_file(_put(pc["projects"] / "ML1" / "notes.txt", "what the file said"))
    staged = pc["own"] / "workspace" / "code_changes" / "my-change" / "files" / "tests" / "x.txt"
    with pytest.raises(pc_tools.PcToolError, match="code change is not staged"):
        pc_tools.write_file(str(staged), "what the file said")
    assert not staged.exists()


# ---- N5: the list of marked files could be flushed with many small writes
def test_a_full_list_of_marked_files_marks_the_whole_workspace(pc, monkeypatch):
    monkeypatch.setattr(pc_tools, "MAX_PRIVATE_FILES", 3)
    workspace = pc["own"] / "workspace"
    pc_tools.read_file(_put(pc["projects"] / "ML1" / "notes.txt", "what the file said"))
    pc_tools.write_file(str(workspace / "private.md"), "what the file said")
    for i in range(6):
        pc_tools.write_file(str(workspace / f"filler-{i}.md"), "x")
    assert pc_tools.ALL_OF_WORKSPACE in pc_tools._private_list()
    assert len(pc_tools._private_list()) <= 4
    taint.reset()                                           # a later, clean waking
    pc_tools.write_file(str(workspace / "later.md"), "written clean")
    assert not taint.private()
    pc_tools.read_file(str(workspace / "private.md"))
    assert taint.private(), "pushed off the list by name, still marked"
    taint.reset()
    pc_tools.read_file(_put(pc["own"] / "report.md", "outside the workspace"))
    assert not taint.private()
