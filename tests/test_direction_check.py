"""direction_check: the frozen direction test must tell a random walk from trending and
mean-reverting series, refuse unusable input, and be wired in as a real tool."""
from __future__ import annotations

import datetime
import math
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pytest

from agent.actions import direction_check as dc
from agent.actions.series_check import SeriesError
from agent.common import paths

SRC = (Path(__file__).resolve().parents[1] / "agent" / "core" / "companion_tools.py").read_text(
    encoding="utf-8")


def _ar1(phi: float, n: int = 3000, seed: int = 7) -> list[float]:
    rng = random.Random(seed)
    r, prev = [], 0.0
    for _ in range(n):
        prev = phi * prev + 0.01 * rng.gauss(0.0, 1.0)
        r.append(prev)
    return r


def _closes(r: list[float]) -> list[float]:
    out, p = [100.0], 0.0
    for x in r:
        p += x
        out.append(100.0 * math.exp(p))
    return out


def test_random_walk_has_variance_ratio_near_one():
    r = _ar1(0.0)
    for q in dc.LAGS:
        v = dc.variance_ratio(r, q)
        assert 0.7 < v["vr"] < 1.3, v


def test_trending_series_has_vr_above_one_and_significant():
    v = dc.variance_ratio(_ar1(0.3), 2)
    assert v["vr"] > 1.1
    assert v["z"] > 3 and v["p"] < 0.01


def test_mean_reverting_series_has_vr_below_one():
    v = dc.variance_ratio(_ar1(-0.3), 2)
    assert v["vr"] < 0.9
    assert v["z"] < -3


def test_blocks_of_up_and_down_days_are_caught_by_momentum_rule():
    r = [0.01 if (i // 30) % 2 == 0 else -0.01 for i in range(900)]
    h = dc.hit_rates(r)
    assert h["momentum"]["rate"] > 0.9
    assert h["momentum"]["diff_vs_base"] > 0.3
    assert h["momentum"]["p"] < 0.001
    assert h["n_scored"] == 900 - dc.TRAIN


def test_evaluate_applies_bonferroni_over_five_tests():
    res = dc.evaluate(_closes(_ar1(0.3)))
    assert res["adj_p"] == pytest.approx(min(1.0, res["best_p"] * 5))
    assert res["adj_p"] < 0.05
    assert "SOME evidence" in dc._verdict(res)


def test_random_walk_verdict_is_not_a_false_alarm_dressed_as_edge():
    # a random walk is no evidence, and no verdict claims a tradable edge, whatever the
    # numbers (until 2026-12-02 the second half was `or adj_p < 0.05`, which allowed it)
    res = dc.evaluate(_closes(_ar1(0.0)))
    assert res["adj_p"] >= 0.05 and "NO evidence" in dc._verdict(res)
    for phi in (0.0, 0.3, 0.6):
        assert "tradable edge" not in dc._verdict(dc.evaluate(_closes(_ar1(phi)))).replace(
            "not a tradable edge", "")


def test_short_or_flat_series_is_refused_in_plain_words():
    with pytest.raises(SeriesError):
        dc.evaluate([100.0 + i for i in range(100)])
    with pytest.raises(SeriesError):
        dc.evaluate([100.0] * 600)


def test_hit_rates_do_not_look_ahead():
    """Changing the very last return must not change any call made before it."""
    r = _ar1(0.2, n=500)
    r2 = list(r)
    r2[-1] = -r2[-1] if r2[-1] != 0 else 0.01
    a, b = dc.hit_rates(r), dc.hit_rates(r2)
    # only the last scored day can differ: at most 1 hit out of n_scored
    assert abs(a["base_rate"] - b["base_rate"]) <= 1.0 / a["n_scored"] + 1e-12
    assert abs(a["momentum"]["rate"] - b["momentum"]["rate"]) <= 1.0 / a["n_scored"] + 1e-12


def test_full_run_on_a_csv_file_inside_the_jail(tmp_path, monkeypatch):
    from agent.core import pc_tools
    monkeypatch.setattr(pc_tools, "ALLOWED_ROOTS", (tmp_path.resolve(),))
    r = _ar1(0.0, n=600, seed=3)
    start = datetime.date(2020, 1, 1)
    lines = ["date,close"] + [f"{start + datetime.timedelta(days=i)},{c:.6f}"
                              for i, c in enumerate(_closes(r))]
    f = tmp_path / "closes.csv"
    f.write_text("\n".join(lines), encoding="utf-8")
    try:
        out = dc.direction_check(str(f))
        assert "direction_check on closes.csv" in out
        assert "Verdict:" in out and "q=10" in out and "not a trading result" in out
    finally:
        f.unlink(missing_ok=True)


def test_tools_are_defined_and_allowed():
    """vol_forecast_check was once allowed by name with no function behind it."""
    from agent.core.companion_tools import PC_TOOL_NAMES
    for name in ("vol_forecast_check", "direction_check"):
        assert f"mcp__companion__{name}" in PC_TOOL_NAMES
        assert f'@tool("{name}"' in SRC, f"{name} is allowed but has no tool function"
