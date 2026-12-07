"""The file guard: where it lives, that it restores, and that a missing list is not silent."""
from __future__ import annotations

import hashlib
import importlib.util
import json
import logging
import os
from pathlib import Path

import pytest

from agent.common import paths

REPO = Path(__file__).resolve().parents[1]


@pytest.fixture()
def hc(tmp_path, monkeypatch):
    spec = importlib.util.spec_from_file_location("healthcheck_under_test", REPO / "healthcheck.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    for handler in list(module.LOG.handlers):  # never write to the real healthcheck.log
        handler.close()
    module.LOG = logging.getLogger("healthcheck-test")
    alerts: list[str] = []
    monkeypatch.setattr(module, "send_alert", alerts.append)
    monkeypatch.setattr(module, "GUARD_MANIFEST", tmp_path / "guard" / "manifest.json")
    monkeypatch.setattr(module, "GUARD_GOLDEN", tmp_path / "guard" / "golden")
    monkeypatch.setattr(module, "GUARD_ALERT_FILE", tmp_path / "guard_alert.day")
    module.alerts = alerts
    return module


def _guard(hc, tmp_path: Path, text: str = "the approved text") -> Path:
    target = tmp_path / "approval.py"
    target.write_text(text, encoding="utf-8")
    hc.GUARD_GOLDEN.mkdir(parents=True)
    (hc.GUARD_GOLDEN / target.name).write_text(text, encoding="utf-8")
    digest = hashlib.sha256(target.read_bytes()).hexdigest()
    hc.GUARD_MANIFEST.write_text(json.dumps({str(target): digest}), encoding="utf-8")
    return target


def test_the_guard_folder_is_the_same_for_every_process(hc):
    spec = importlib.util.spec_from_file_location("healthcheck_plain", REPO / "healthcheck.py")
    plain = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(plain)
    for handler in list(plain.LOG.handlers):
        handler.close()
    assert plain.GUARD_DIR == paths.GUARD_DIR
    # a packaged app (the Claude desktop app) gives its processes a private copy of AppData
    assert "appdata" not in str(paths.GUARD_DIR).lower()
    assert paths.GUARD_MANIFEST.parent == paths.GUARD_DIR == paths.GUARD_GOLDEN_DIR.parent


def test_an_untouched_file_brings_no_alert(hc, tmp_path):
    target = _guard(hc, tmp_path)
    hc.verify_guard()
    assert hc.alerts == [] and target.read_text(encoding="utf-8") == "the approved text"


def test_a_changed_protected_file_is_put_back_and_reported(hc, tmp_path):
    target = _guard(hc, tmp_path)
    target.write_text("something else", encoding="utf-8")
    hc.verify_guard()
    assert target.read_text(encoding="utf-8") == "the approved text"
    assert len(hc.alerts) == 1 and "approval.py" in hc.alerts[0]


def test_a_deleted_protected_file_is_put_back(hc, tmp_path):
    target = _guard(hc, tmp_path)
    os.remove(target)
    hc.verify_guard()
    assert target.read_text(encoding="utf-8") == "the approved text"


def test_a_bad_golden_copy_is_reported_and_nothing_is_overwritten(hc, tmp_path):
    target = _guard(hc, tmp_path)
    target.write_text("something else", encoding="utf-8")
    (hc.GUARD_GOLDEN / target.name).write_text("a third text", encoding="utf-8")
    hc.verify_guard()
    assert target.read_text(encoding="utf-8") == "something else"
    assert len(hc.alerts) == 1 and "NO VALID GOLDEN" in hc.alerts[0]


@pytest.mark.parametrize("content", [None, "", "{", "{}", "[]"])
def test_a_missing_or_empty_list_alerts_once_a_day_not_never(hc, content):
    if content is not None:
        hc.GUARD_MANIFEST.parent.mkdir(parents=True)
        hc.GUARD_MANIFEST.write_text(content, encoding="utf-8")
    hc.verify_guard()
    hc.verify_guard()
    hc.verify_guard()
    assert len(hc.alerts) == 1 and "guard is off" in hc.alerts[0]
    hc.GUARD_ALERT_FILE.write_text("2000-01-01", encoding="utf-8")  # another day
    hc.verify_guard()
    assert len(hc.alerts) == 2
