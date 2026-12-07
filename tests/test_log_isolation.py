"""Guard for conftest.py: no test may log into the production agent.log."""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import conftest
from agent.common import logging_setup, paths


def test_loggers_write_outside_the_production_log_dir():
    log = logging_setup.get_logger("companion.isolation-check", "agent.log")
    targets = [Path(h.baseFilename).resolve() for h in log.handlers
               if hasattr(h, "baseFilename")]
    assert targets, "expected a file handler"
    prod = conftest.PRODUCTION_LOGS_DIR.resolve()
    for t in targets:
        assert prod not in t.parents, f"test logging leaked into production: {t}"
    assert paths.LOGS_DIR.resolve() != prod
