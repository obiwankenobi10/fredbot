"""vol_forecast_check: ONE fixed out-of-sample test on ONE price file, run by code.

Why it exists: when the owner asks "does this model forecast the volatility of a price
series better than a plain average?", Fred used to answer with prose. This runs the same pre-set experiment
every time and returns numbers, so the answer cannot drift with how Fred feels about it.

The protocol is frozen here on purpose (no parameters from the caller, nothing to tune,
so there is no search to get lucky in):
  * variance proxy: Parkinson high-low range if the file has high+low, else the squared
    close-to-close log return;
  * model: HAR (Corsi 2009), next-day proxy on [yesterday, last-5-day mean, last-22-day
    mean] by least squares, expanding window, refit every few weeks, first 250 samples
    are training only;
  * baseline: trailing 22-day mean of the proxy, no fitting;
  * losses: QLIKE and squared error against the next day's proxy, compared with a
    Diebold-Mariano test (Newey-West, lag 5).
Pure standard library, read-only, jailed by pc_tools._safe_path. Not a trading result.
"""
from __future__ import annotations

import csv
import math
from pathlib import Path
from typing import Any

from agent.core import pc_tools

MAX_BYTES = 25_000_000
MAX_ROWS = 300_000
MIN_TRAIN = 250       # training samples before the first out-of-sample forecast
MIN_OOS = 60          # fewer out-of-sample days than this and the numbers mean nothing
LOOKBACK = 21         # index of the first usable day: the 22-day mean needs 21 earlier days
REFIT_MIN = 21        # refit at least every 21 days
FLOOR = 1e-10         # variance proxy floor (a zero-range day must not break QLIKE)
MIN_FORECAST = 0.01   # forecasts are clipped to 1% of the average training variance
DM_LAG = 5

_CLOSE_NAMES = ("close", "adj close", "adj_close", "adjclose", "price", "last")
_DATE_NAMES = ("date", "datetime", "timestamp", "time", "open_time", "open time", "day")


class SeriesError(ValueError):
    """The file cannot be tested; the message says why in plain words."""


def _col(low_header: list[str], names: tuple[str, ...]) -> int | None:
    for name in names:
        if name in low_header:
            return low_header.index(name)
    return None


def load_series(raw_path: str) -> dict[str, Any]:
    """Read closes (and highs/lows when every row has them) in time order."""
    target = pc_tools._safe_path(raw_path)          # raises PcToolError outside the jail
    if not target.is_file():
        raise SeriesError(f"not a file: {target}")
    if target.suffix.lower() not in (".csv", ".txt"):
        raise SeriesError("only .csv or .txt price files are read")
    if target.stat().st_size > MAX_BYTES:
        raise SeriesError(f"file is larger than {MAX_BYTES // 1_000_000} MB")
    with target.open("r", encoding="utf-8-sig", errors="replace", newline="") as fh:
        rows = []
        for row in csv.reader(fh):
            rows.append(row)
            if len(rows) > MAX_ROWS:
                raise SeriesError(f"more than {MAX_ROWS} rows; give it a daily file")
    if len(rows) < 2:
        raise SeriesError("the file has no data rows")
    header = [h.strip().lower() for h in rows[0]]
    ci = _col(header, _CLOSE_NAMES)
    if ci is None:
        raise SeriesError("no close column found; the header is: " + ", ".join(header)[:200])
    di = _col(header, _DATE_NAMES)
    hi = _col(header, ("high",))
    li = _col(header, ("low",))
    recs = []                                       # (time key, close, high, low)
    ranges_ok = hi is not None and li is not None
    for row in rows[1:]:
        try:
            close = float(row[ci])
        except (ValueError, IndexError):
            continue
        if not (close > 0 and math.isfinite(close)):
            continue
        high = low = None
        if ranges_ok:
            try:
                high, low = float(row[hi]), float(row[li])
            except (ValueError, IndexError):
                high = low = None
            if high is None or not (math.isfinite(high) and math.isfinite(low)
                                    and high >= low > 0):
                ranges_ok = False
        key: Any = len(recs)
        if di is not None and di < len(row):
            raw = row[di].strip()
            try:
                key = float(raw)
            except ValueError:
                key = raw
        recs.append((key, close, high, low))
    if not recs:
        raise SeriesError("no usable close prices were found")
    try:
        if len(recs) > 1 and recs[0][0] > recs[-1][0]:
            recs.reverse()                           # newest-first file: put it in time order
    except TypeError:
        pass                                         # mixed key types: keep the file order
    return {"closes": [r[1] for r in recs],
            "highs": [r[2] for r in recs] if ranges_ok else None,
            "lows": [r[3] for r in recs] if ranges_ok else None,
            "rows": len(recs), "file": target.name}


def variance_proxy(closes: list[float], highs: list[float] | None,
                   lows: list[float] | None) -> tuple[list[float], str]:
    if highs and lows and len(highs) == len(closes):
        k = 1.0 / (4.0 * math.log(2.0))
        return [k * math.log(h / l) ** 2 for h, l in zip(highs, lows)], "Parkinson high-low range"
    return ([math.log(closes[i] / closes[i - 1]) ** 2 for i in range(1, len(closes))],
            "squared close-to-close return")


def _solve(a: list[list[float]], b: list[float]) -> list[float] | None:
    """Gaussian elimination with pivoting; None when the system is (nearly) singular."""
    k = len(b)
    m = [list(a[i]) + [b[i]] for i in range(k)]
    scale = max(abs(a[i][i]) for i in range(k)) or 1.0
    for c in range(k):
        p = max(range(c, k), key=lambda r: abs(m[r][c]))
        if abs(m[p][c]) < 1e-10 * scale:
            return None
        m[c], m[p] = m[p], m[c]
        for r in range(c + 1, k):
            f = m[r][c] / m[c][c]
            for j in range(c, k + 1):
                m[r][j] -= f * m[c][j]
    x = [0.0] * k
    for i in range(k - 1, -1, -1):
        x[i] = (m[i][k] - sum(m[i][j] * x[j] for j in range(i + 1, k))) / m[i][i]
    return x


def _features(p: list[float], t: int) -> tuple[float, float, float]:
    return (p[t], sum(p[t - 4:t + 1]) / 5.0, sum(p[t - 21:t + 1]) / 22.0)


def run_forecasts(proxy: list[float]) -> dict[str, Any]:
    """Walk forward and return every forecast. Nothing after origin t is used at t."""
    n = len(proxy)
    t0 = LOOKBACK + MIN_TRAIN
    n_oos = n - 1 - t0
    if n_oos < MIN_OOS:
        raise SeriesError(f"too short: needs at least {t0 + 1 + MIN_OOS} daily rows of "
                          f"usable prices, this has {n}")
    scale = sum(max(x, FLOOR) for x in proxy[:t0 + 1]) / (t0 + 1)
    if scale <= 2 * FLOOR:
        raise SeriesError("the price series has almost no movement; nothing to forecast")
    p = [max(x, FLOOR) / scale for x in proxy]       # units: average early variance = 1
    refit_every = max(REFIT_MIN, n_oos // 100)
    a = [[0.0] * 4 for _ in range(4)]
    b = [0.0] * 4
    added = LOOKBACK - 1
    beta: list[float] | None = None
    origins, actual, har, base = [], [], [], []
    clipped = 0
    refits = 0
    singular = 0
    for t in range(t0, n - 1):
        if (t - t0) % refit_every == 0:
            while added < t - 1:                     # samples whose target is known at t
                added += 1
                x = (1.0, *_features(p, added))
                y = p[added + 1]
                for i in range(4):
                    b[i] += x[i] * y
                    for j in range(4):
                        a[i][j] += x[i] * x[j]
            beta = _solve(a, b)
            refits += 1
            if beta is None:
                singular += 1
        d, w, m = _features(p, t)
        f = m if beta is None else beta[0] + beta[1] * d + beta[2] * w + beta[3] * m
        if f < MIN_FORECAST:
            f = MIN_FORECAST
            clipped += 1
        origins.append(t)
        actual.append(p[t + 1])
        har.append(f)
        base.append(max(m, MIN_FORECAST))            # same floor for both, so it is fair
    return {"origins": origins, "actual": actual, "har": har, "base": base, "scale": scale,
            "refit_every": refit_every, "refits": refits, "singular_refits": singular,
            "clipped": clipped}


def _qlike(y: float, f: float) -> float:
    r = y / f
    return r - math.log(r) - 1.0


def dm_test(d: list[float], lag: int = DM_LAG) -> tuple[float | None, float | None]:
    """Diebold-Mariano z and two-sided p for mean(d) = 0, Newey-West variance."""
    n = len(d)
    if n < 2:
        return None, None
    mean = sum(d) / n
    dc = [x - mean for x in d]
    var = sum(x * x for x in dc) / n
    for k in range(1, lag + 1):
        gk = sum(dc[i] * dc[i - k] for i in range(k, n)) / n
        var += 2.0 * (1.0 - k / (lag + 1.0)) * gk
    if var <= 1e-30:
        return None, None
    z = mean / math.sqrt(var / n)
    return z, math.erfc(abs(z) / math.sqrt(2.0))


def _verdict(z: float | None, gain: float) -> str:
    if z is None:
        return "no difference measurable"
    if abs(z) < 1.96:
        return "no clear difference (p >= 0.05)"
    return "HAR better (p < 0.05)" if gain > 0 else "baseline better (p < 0.05)"


def evaluate(proxy: list[float]) -> dict[str, Any]:
    run = run_forecasts(proxy)
    y, fh, fb = run["actual"], run["har"], run["base"]
    n = len(y)
    out: dict[str, Any] = {k: run[k] for k in ("refit_every", "refits", "singular_refits",
                                                "clipped")}
    out["n_oos"] = n
    for name, loss in (("qlike", _qlike), ("mse", lambda yy, ff: (yy - ff) ** 2)):
        lh = [loss(a, f) for a, f in zip(y, fh)]
        lb = [loss(a, f) for a, f in zip(y, fb)]
        mh, mb = sum(lh) / n, sum(lb) / n
        gain = (1.0 - mh / mb) * 100.0 if mb > 0 else 0.0
        z, pv = dm_test([x - h for x, h in zip(lb, lh)])
        unit = run["scale"] ** 2 if name == "mse" else 1.0
        out[name] = {"har": mh * unit, "baseline": mb * unit, "har_gain_pct": gain,
                     "dm_z": z, "p": pv, "verdict": _verdict(z, gain)}
    return out


def format_report(info: dict[str, Any], proxy_name: str, res: dict[str, Any]) -> str:
    def line(label: str, r: dict[str, Any]) -> str:
        z = "n/a" if r["dm_z"] is None else f"{r['dm_z']:+.2f}"
        p = "n/a" if r["p"] is None else f"{r['p']:.3f}"
        return (f"{label}: HAR {r['har']:.6g} vs baseline {r['baseline']:.6g} "
                f"(HAR gain {r['har_gain_pct']:+.1f}%), DM z {z}, p {p} -> {r['verdict']}")
    return "\n".join([
        f"vol_forecast_check on {info['file']}: {info['rows']} rows read, proxy = {proxy_name}.",
        f"{res['n_oos']} out-of-sample days, refit every {res['refit_every']} days "
        f"({res['refits']} fits, {res['singular_refits']} unusable, "
        f"{res['clipped']} forecasts clipped).",
        line("QLIKE (lower is better)", res["qlike"]),
        line("Squared error (lower is better)", res["mse"]),
        "Limits: one series, one fixed protocol, no search, so the p-values are not "
        "corrected for any other test run on related data. The proxy is noisy, which is fine "
        "for ranking two forecasts but means the absolute errors are not volatility errors. "
        "This is a forecasting check, not a trading result.",
    ])


def vol_forecast_check(raw_path: str) -> str:
    """Load one file, run the frozen protocol, return the report text."""
    info = load_series(raw_path)
    proxy, name = variance_proxy(info["closes"], info["highs"], info["lows"])
    return format_report(info, name, evaluate(proxy))
