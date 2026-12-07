"""Fred is told today's date and that an unknown name is not a fake one.

2026-11-17: Fred told the owner "there's no such Claude release" about Claude Fable 5.2, a real
model released after Fred's model was trained. His prompt carried no date and no rule to
check before denying that something exists.
"""
from __future__ import annotations

import datetime as dt
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from agent.common.config import CompanionConfig
from agent.memory import context


def test_every_waking_knows_the_date_and_the_check_rule():
    cfg = CompanionConfig()
    for purpose in ("conversation", "explore"):
        before = dt.date.today()        # the day may change between these three lines
        prompt = context.build_system_prompt(cfg, purpose=purpose, journal=None)
        assert any(f"Today is {day.strftime('%A %Y-%m-%d')}." in prompt
                   for day in {before, dt.date.today()})
        assert "What you know has an end date" in prompt
        # 2026-11-23: the way out ("say you haven't checked") was taken; now: look it up.
        assert "look it up before you answer" in prompt and "Do not offer to check" in prompt
        # The model is named by Brain.waking, which knows which one runs (test_model_split).
        assert cfg.model_id not in prompt and cfg.chat_model_id not in prompt


def test_the_date_sits_at_the_end_so_the_stable_prefix_stays_cacheable():
    prompt = context.build_system_prompt(CompanionConfig(), purpose="explore", journal=None)
    assert prompt.index("What you know has an end date") < prompt.index("Today is ")
    assert prompt.rindex("---") < prompt.index("Today is ")
