"""direction_check: ONE frozen, no-parameter test of whether a price file's DIRECTION is
predictable, run by code so the answer cannot drift with how Fred feels about it.

Companion to series_check (which tests volatility forecasts). Protocol, frozen on purpose:
  * daily log returns from the close column;
  * Lo-MacKinlay variance ratio VR(q) at q = 2, 5, 10, with the heteroskedasticity-robust
    z* (valid when volatility clusters, as it does in most financial returns). VR > 1 means trending,
    VR < 1 means mean-reverting, VR = 1 is a random walk;
  * walk-forward hit rate of two fixed rules (follow yesterday's sign, follow the sign of
    the trailing 20-day return) against a baseline of "predict the sign that has been more
    common so far". The first 250 returns are history only. Zero-return days are skipped;
    a rule with a zero signal falls back to the baseline's call;
  * the five p-values form one family, Bonferroni-corrected (times 5).
Pure standard library, read-only, jailed by pc_tools._safe_path via series_check.load_series.
A statistic about the past, before any cost or slippage. Not a trading result.
"""
from __future__ import annotations

import math
from typing import Any

from agent.actions import series_check
from agent.actions.series_check import SeriesError

LAGS = (2, 5, 10)
TRAIN = 250            # returns used as history only before the first out-of-sample call
MIN_OOS = 100          # fewer scored days than this and the hit rates mean nothing
TREND_WINDOW = 20
N_TESTS = len(LAGS) + 2    # Bonferroni family: 3 variance ratios + 2 hit-rate rules


def log_returns(closes: list[float]) -> list[float]:
    return [math.log(closes[i] / closes[i - 1]) for i in range(1, len(closes))]


def _p_two_sided(z: float | None) -> float | None:
    return None if z is None else math.erfc(abs(z) / math.sqrt(2.0))


def variance_ratio(r: list[float], q: int) -> dict[str, Any]:
    """Lo-MacKinlay (1988) VR(q) with the heteroskedasticity-robust z*."""
    n = len(r)
    if q < 2 or n < 4 * q:
        raise SeriesError(f"too few returns ({n}) for a variance ratio at lag {q}")
    mu = sum(r) / n
    a = [x - mu for x in r]
    a2 = [x * x for x in a]
    sa = sum(a2) / (n - 1)
    if sa <= 1e-30:
        raise SeriesError("the price series has almost no movement; nothing to test")
    cum = [0.0]
    for x in r:
        cum.append(cum[-1] + x)                      # cum[t] = ln P_t - ln P_0
    m = q * (n - q + 1) * (1.0 - q / n)
    sc = sum((cum[t] - cum[t - q] - q * mu) ** 2 for t in range(q, n + 1)) / m
    vr = sc / sa
    den = sum(a2) ** 2
    theta = 0.0
    for j in range(1, q):
        num = sum(a2[t] * a2[t - j] for t in range(j, n))
        theta += (2.0 * (q - j) / q) ** 2 * (n * num / den)
    z = (vr - 1.0) * math.sqrt(n) / math.sqrt(theta) if theta > 1e-30 else None
    return {"q": q, "vr": vr, "z": z, "p": _p_two_sided(z)}


def _sign(x: float) -> int:
    return 1 if x > 0 else (-1 if x < 0 else 0)


def hit_rates(r: list[float]) -> dict[str, Any]:
    """Walk forward: each call at day t uses only returns before t."""
    n = len(r)
    if n - TRAIN < MIN_OOS:
        raise SeriesError(f"too short: needs at least {TRAIN + MIN_OOS + 1} daily rows, "
                          f"this has {n + 1}")
    ups = sum(1 for x in r[:TRAIN] if x > 0)
    downs = sum(1 for x in r[:TRAIN] if x < 0)
    hits: dict[str, list[int]] = {"base": [], "momentum": [], "trend20": []}
    for t in range(TRAIN, n):
        y = _sign(r[t])
        if y != 0:
            base = 1 if ups >= downs else -1
            mom = _sign(r[t - 1]) or base
            trend = _sign(sum(r[t - TREND_WINDOW:t])) or base
            hits["base"].append(int(base == y))
            hits["momentum"].append(int(mom == y))
            hits["trend20"].append(int(trend == y))
        ups += y > 0
        downs += y < 0
    k = len(hits["base"])
    if k < MIN_OOS:
        raise SeriesError("too many zero-return days to score the rules")
    out: dict[str, Any] = {"n_scored": k}
    out["base_rate"] = sum(hits["base"]) / k
    for name in ("momentum", "trend20"):
        h = hits[name]
        d = [x - b for x, b in zip(h, hits["base"])]
        md = sum(d) / k
        sd = math.sqrt(sum((x - md) ** 2 for x in d) / (k - 1))
        z = md / (sd / math.sqrt(k)) if sd > 1e-12 else None
        out[name] = {"rate": sum(h) / k, "diff_vs_base": md, "z": z, "p": _p_two_sided(z)}
    return out


def evaluate(closes: list[float]) -> dict[str, Any]:
    r = log_returns(closes)
    vrs = [variance_ratio(r, q) for q in LAGS]
    hr = hit_rates(r)
    ps = [v["p"] for v in vrs if v["p"] is not None]
    ps += [hr[k]["p"] for k in ("momentum", "trend20") if hr[k]["p"] is not None]
    best = min(ps) if ps else None
    adj = None if best is None else min(1.0, best * N_TESTS)
    return {"n_returns": len(r), "vr": vrs, "hits": hr, "best_p": best, "adj_p": adj}


def _verdict(res: dict[str, Any]) -> str:
    adj = res["adj_p"]
    if adj is None:
        return "no test could be computed"
    if adj >= 0.05:
        return ("NO evidence the direction is predictable: after correcting for running 5 "
                f"tests, the best p is {adj:.3f} (>= 0.05)")
    return (f"SOME evidence of predictability: best corrected p = {adj:.3f} (< 0.05). That "
            "is a statistic about the past, before costs; it is not a tradable edge")


def _fmt(x: float | None, spec: str) -> str:
    return "n/a" if x is None else format(x, spec)


def format_report(info: dict[str, Any], res: dict[str, Any]) -> str:
    lines = [f"direction_check on {info['file']}: {info['rows']} rows read, "
             f"{res['n_returns']} daily log returns.",
             "Variance ratio (1 = random walk, >1 trending, <1 mean-reverting; robust z*):"]
    for v in res["vr"]:
        lines.append(f"  q={v['q']}: VR {v['vr']:.3f}, z* {_fmt(v['z'], '+.2f')}, "
                     f"p {_fmt(v['p'], '.3f')}")
    h = res["hits"]
    lines.append(f"Walk-forward hit rate on {h['n_scored']} out-of-sample days "
                 f"(baseline 'more common sign so far': {h['base_rate'] * 100:.1f}%):")
    for key, label in (("momentum", "follow yesterday's sign"),
                       ("trend20", "follow the trailing 20-day sign")):
        x = h[key]
        lines.append(f"  {label}: {x['rate'] * 100:.1f}% ({x['diff_vs_base'] * 100:+.1f} pts vs "
                     f"baseline), z {_fmt(x['z'], '+.2f')}, p {_fmt(x['p'], '.3f')}")
    lines.append("Verdict: " + _verdict(res))
    lines.append("Limits: one series, one fixed protocol, five tests corrected together but "
                 "not against any other test run on related data. Overlapping-window variance "
                 "ratios are not independent across lags. No costs, no slippage, no position "
                 "sizing: this is not a trading result.")
    return "\n".join(lines)


def direction_check(raw_path: str) -> str:
    """Load one file, run the frozen protocol, return the report text."""
    info = series_check.load_series(raw_path)
    return format_report(info, evaluate(info["closes"]))
