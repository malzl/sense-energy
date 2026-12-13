"""Next-day review warning (protocol H8, illustration), lead 1, test year.

    .venv/bin/python code/scripts/hospital_forecast_v2/warning.py

Event: a site's largest half-hour import on the target day exceeds the 90th percentile of its daily
maxima over complete training days. Only target days with all 48 half-hours original are used.
Probability of exceedance implied by a forecast: the identical-rank daily maximum of the
half-hour quantile functions (piecewise linear between the 13 levels, constant beyond 0.05 and
0.95, so probabilities are confined to [0.05, 0.95]). For a grid of probability thresholds the
warning rate (warnings per site-day) and the share of events missed are computed; models are
compared at a matched warning rate equal to the event rate, with a 14-day block bootstrap of
the difference in misses (ties in probability broken by the forecast median of the daily maximum
relative to the threshold). Brier scores are reported as well.
"""

import json

import numpy as np
import pandas as pd
from common import DAYS, LEVELS, MEDIAN, OUT, load_panel
from score import test_cases

MODELS = [
    "large_c32768_flag",
    "large_c32768_none",
    "lgb_long",
    "lgb_calendar",
    "kde_holiday",
    "weekly_analogue",
    "climatology",
]


def thresholds(a):
    day = pd.to_datetime(a["day"])
    train = np.asarray((day >= DAYS["train"][0]) & (day <= DAYS["train"][1]))
    y = a["y"][train]
    d = day[train]
    out = []
    for j in range(y.shape[1]):
        s = pd.Series(y[:, j]).groupby(np.asarray(d)).agg(["max", "count"])
        out.append(s["max"][s["count"] == 48].quantile(0.9))
    return np.array(out)


def exceedance(q, thr):
    """P(max_t Y_t > thr) under identical ranks: 1 - p where max_t Q_t(p) = thr."""
    m = q.max(axis=1)  # (n, levels): the identical-rank quantiles of the daily maximum
    p = np.empty(len(m))
    for i in range(len(m)):
        p[i] = np.interp(thr[i], m[i], LEVELS, left=LEVELS[0], right=LEVELS[-1])
    return 1 - p


def main():
    a, roster = load_panel()
    thr = thresholds(a)
    c = test_cases(1)
    t = c["first"].to_numpy()[:, None] + np.arange(48)
    y = a["y"][t, c.j.to_numpy()[:, None]]
    full = np.isfinite(y).all(1) & ~c.clock_change.to_numpy()
    c, y = c[full].reset_index(drop=True), y[full]
    event = y.max(1) > thr[c.j]
    blocks = ((c.day - c.day.min()).dt.days // 14).to_numpy()
    rate = event.mean()
    res, curves = {}, []
    probs = {}
    for m in MODELS:
        f = OUT / "forecasts/d01" / f"{m}.npy"
        if not f.exists():
            continue
        q = np.load(f)[full]
        p = exceedance(q, thr[c.j])
        probs[m] = p
        for tau in np.linspace(0.05, 0.95, 91):
            w = p >= tau
            curves.append(
                dict(
                    model=m, tau=tau, warning_rate=w.mean(), missed=(event & ~w).sum() / event.sum()
                )
            )
        # matched warning rate: warn on the top `rate` share of probabilities. Probabilities are
        # confined to [0.05, 0.95], so ties are broken by the forecast median of the daily maximum
        # relative to the threshold (not by row order).
        k = int(round(rate * len(p)))
        ratio = q.max(axis=1)[:, MEDIAN] / thr[c.j]
        top = np.zeros(len(p), bool)
        top[np.lexsort((-ratio, -p))[:k]] = True
        res[m] = dict(
            brier=float(np.mean((p - event) ** 2)),
            missed_at_matched_rate=float((event & ~top).sum() / event.sum()),
            false_at_matched_rate=float((~event & top).sum() / max(top.sum(), 1)),
            top=top,
        )
    base = "large_c32768_flag"
    rng = np.random.default_rng(413)
    ub = np.unique(blocks)
    for m in res:
        if m == base:
            continue
        miss_m = (event & ~res[m]["top"]).astype(float)
        miss_b = (event & ~res[base]["top"]).astype(float)
        bs = []
        for _ in range(3999):
            pick = rng.choice(ub, len(ub))
            idx = np.concatenate([np.flatnonzero(blocks == b) for b in pick])
            e = event[idx].sum()
            bs.append((miss_m[idx].sum() - miss_b[idx].sum()) / max(e, 1))
        res[m]["missed_minus_flag"] = float((miss_m.sum() - miss_b.sum()) / event.sum())
        res[m]["missed_minus_flag_lo"], res[m]["missed_minus_flag_hi"] = map(
            float, np.quantile(bs, [0.025, 0.975])
        )
    for m in res:
        res[m].pop("top")
    dest = OUT / "warning"
    dest.mkdir(exist_ok=True)
    pd.DataFrame(curves).to_csv(dest / "curves.csv", index=False)
    summary = dict(
        site_days=int(len(c)),
        events=int(event.sum()),
        event_rate=float(rate),
        sites=int(c.j.nunique()),
        models=res,
    )
    (dest / "summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
