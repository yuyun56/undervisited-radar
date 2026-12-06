#!/usr/bin/env python3
"""Undervisited Radar: Rank the Next Roblox Breakout.

Reads one JSON snapshot from stdin and writes {"ranked": [...]} to stdout.

Approach
--------
Momentum features are computed for every game (growth of daily visits,
recent slope on a log scale, session length, favourites per visit, ...).
Percentile features are computed within the snapshot over eligible games
only (visits < 25000). Those features feed a logistic model fitted
offline on the kit's 12 practice snapshots with known outcomes.

The pick threshold (p >= 0.30) is deliberate: grading gives partial
DCG-style credit per correct pick, an empty list scores full marks when
nothing breaks out, and every wrong pick dilutes the score, so the
program only names games it is confident about.

Standard library only. No network, no file reads, no randomness, no clock.
"""

import bisect
import json
import math
import sys

# Logistic model fitted offline on the 12 practice snapshots.
# Each entry: (mean, scale, coef) in the exact feature order used below.
INTERCEPT = -5.790243
MODEL = [
    (1.110747, 1.82158, 0.582805),    # 1. g3
    (0.211778, 0.388749, 0.567707),   # 2. last3_slope
    (0.357101, 0.141191, 0.711848),   # 3. lastshare
    (4.727516, 1.571009, 0.569763),   # 4. loglast1
    (4.712229, 1.546112, 0.355488),   # 5. loglast3
    (0.502595, 0.288664, 0.636166),   # 6. pct_fpv
    (0.503167, 0.288081, 0.427294),   # 7. pct_loglast3
    (0.504505, 0.288283, 0.470736),   # 8. pct_sess
    (0.504143, 0.288748, -0.739659),  # 9. pct_slope
    (0.409529, 0.173186, 0.472827),   # 10. posfrac
    (0.097414, 0.503947, 0.751357),   # 11. slope * loglast3
    (0.003644, 0.004324, -0.126541),  # 12. fpv^2
    (24.595563, 14.283589, 0.263978), # 13. loglast3^2
    (4.551913, 8.243367, -0.430219),  # 14. g3^2
    (0.035081, 0.104954, -1.602411),  # 15. slope5^2
]
THRESHOLD = 0.30
MAX_PICKS = 10
VISIT_CAP = 25000


def _num(value, default=0.0):
    try:
        if value is None:
            return default
        return float(value)
    except (TypeError, ValueError):
        return default


def _log_slope(values):
    """Least-squares slope of y = ln(v+1) over x = 0..len(values)-1."""
    n = len(values)
    if n < 2:
        return 0.0
    ys = [math.log(v + 1.0) for v in values]
    x_mean = (n - 1) / 2.0
    y_mean = sum(ys) / n
    num = 0.0
    den = 0.0
    for x, y in enumerate(ys):
        dx = x - x_mean
        num += dx * (y - y_mean)
        den += dx * dx
    if den == 0:
        return 0.0
    return num / den


def _features(game):
    """Compute the raw (pre-percentile) features for one game dict."""
    vis = _num(game.get("visits", 0))
    fav = _num(game.get("favorites", 0))
    sess = _num(game.get("avg_session_min", 0))

    raw_daily = game.get("daily_visits", [])
    if not isinstance(raw_daily, list):
        raw_daily = []
    d = [_num(v) for v in raw_daily]
    n = len(d)
    if n == 0:
        d = [0.0]
        n = 1

    fpv = fav / max(1.0, vis)

    # Active tail: from the first positive day onward.
    nz = [i for i, v in enumerate(d) if v > 0]
    active = d[nz[0]:] if nz else [0.0]

    # Slope is fitted on ln(v + 1) over the active tail, not the raw
    # series: leading zero days before a game finds its first players
    # would otherwise flatten a genuine breakout trend. slope5 is the
    # same fit over just the last 5 active days, falling back to slope
    # when the active tail is shorter than 5 days.
    slope = _log_slope(active) if len(active) >= 3 else 0.0
    slope5 = _log_slope(active[-5:]) if len(active) >= 5 else slope

    last3 = sum(d[-3:]) / len(d[-3:])
    first3 = sum(d[:3]) / len(d[:3])
    g3 = math.log((last3 + 5.0) / (first3 + 5.0))

    last3_slope = math.log(1.0 + last3) * max(0.0, slope)
    lastshare = d[-1] / max(1.0, sum(d[-3:]))
    loglast1 = math.log(1.0 + d[-1])
    loglast3 = math.log(1.0 + last3)

    ups = sum(1 for i in range(1, n) if d[i] > d[i - 1])
    posfrac = ups / max(1, n - 1)

    return {
        "fpv": fpv,
        "sess": sess,
        "slope": slope,
        "slope5": slope5,
        "g3": g3,
        "last3_slope": last3_slope,
        "lastshare": lastshare,
        "loglast1": loglast1,
        "loglast3": loglast3,
        "posfrac": posfrac,
    }


def rank(snapshot):
    if not isinstance(snapshot, dict):
        return []
    games = snapshot.get("games", [])
    if not isinstance(games, list):
        return []

    eligible = []
    for game in games:
        if not isinstance(game, dict):
            continue
        gid = game.get("id")
        if gid is None:
            continue
        if _num(game.get("visits", 0)) >= VISIT_CAP:
            continue
        eligible.append((str(gid), _features(game)))

    if not eligible:
        return []

    total = len(eligible)

    # Percentile of a value within this snapshot's eligible pool:
    # pct_X = (# eligible games with X <= this game's X) / (# eligible).
    # The pool is deliberately the eligible games only (visits < 25000);
    # including already-popular games would compress every percentile
    # and change the model's inputs away from how it was fitted.
    # Sorted lists + bisect_right give exactly that count in O(log n)
    # per lookup (instead of a linear scan per game), so even a snapshot
    # with thousands of eligible games ranks in well under 2 seconds.
    sorted_vals = {
        key: sorted(f[key] for _, f in eligible)
        for key in ("fpv", "loglast3", "sess", "slope")
    }

    def pct(key, value):
        return bisect.bisect_right(sorted_vals[key], value) / total

    scored = []
    for gid, f in eligible:
        pct_fpv = pct("fpv", f["fpv"])
        pct_loglast3 = pct("loglast3", f["loglast3"])
        pct_sess = pct("sess", f["sess"])
        pct_slope = pct("slope", f["slope"])

        inputs = [
            f["g3"],
            f["last3_slope"],
            f["lastshare"],
            f["loglast1"],
            f["loglast3"],
            pct_fpv,
            pct_loglast3,
            pct_sess,
            pct_slope,
            f["posfrac"],
            f["slope"] * f["loglast3"],
            f["fpv"] ** 2,
            f["loglast3"] ** 2,
            f["g3"] ** 2,
            f["slope5"] ** 2,
        ]
        z = INTERCEPT
        for x, (mean, scale, coef) in zip(inputs, MODEL):
            z += ((x - mean) / scale) * coef
        # Sigmoid, written in a numerically stable way.
        if z >= 0:
            p = 1.0 / (1.0 + math.exp(-z))
        else:
            ez = math.exp(z)
            p = ez / (1.0 + ez)
        if p >= THRESHOLD:
            scored.append((gid, p))

    # Best pick first; ties broken by id ascending for determinism.
    scored.sort(key=lambda item: (-item[1], item[0]))
    return [gid for gid, _ in scored[:MAX_PICKS]]


def main():
    try:
        snapshot = json.load(sys.stdin)
        ranked = rank(snapshot)
    except Exception:
        ranked = []
    sys.stdout.write(json.dumps({"ranked": ranked}) + "\n")


if __name__ == "__main__":
    main()
