"""Rows for Table 1, the input comparisons and Supplementary Data 2 and 3.

    python report.py history               the benchmark rows only
    python report.py history calendar ...  also the comparison of input sets

Point scores, site quartiles and 95% intervals follow paper_high_demand.report
and paper_inputs.comparisons: 3,999 draws of exponential weights on 29 fortnights
of issue dates. The original SARIMA must reproduce its published rows first.
Writes aggregate tables only.
"""

import sys

import numpy as np
import pandas as pd
from data import HOME

from cadence_scores import window_labels  # isort: skip
from grid import load  # isort: skip
from paper_high_demand import DAYS, GROUPS, METRICS  # isort: skip
from summarise import B  # isort: skip
from testscore import CASES, SCORES  # isort: skip

PUBLISHED = HOME.parent / "data/24h"
DAYTYPES = ["day_1_weekday", "day_1_weekend", "day_1_bank_holiday"]
STEPS = [
    ("history", "calendar", "Calendar"),
    ("calendar", "temperature", "Temperature"),
    ("temperature", "solar", "Solar irradiance"),
]


def draws(n):
    return np.random.default_rng(20261221).exponential(size=(B, n))


def groups(a):
    return {"All": np.ones(77, bool), **{g: a["service"] == k for k, g in enumerate(GROUPS)}}


def read(key):
    with np.load(SCORES / f"{key}.npz") as f:
        x = f["totals"]
    assert x[..., 0].sum() == CASES
    return np.concatenate([x, x.sum(axis=2, keepdims=True)], axis=2)


def benchmark(key, name, a):
    x, w = read(key), draws(29)
    site = 100 * x[..., 1:].sum(0) / x[..., :1].sum(0)
    rows = []
    for d, lead in enumerate(DAYS):
        v = (w @ x[:, :, d].reshape(29, -1)).reshape(B, 77, -1)
        mean = 100 * v[..., 1:] / v[..., :1]
        for group, m in groups(a).items():
            lo, hi = np.quantile(mean[:, m].mean(1), [0.025, 0.975], axis=0)
            row = dict(method=key, label=name, service=group, sites=m.sum(), lead_window=lead)
            row |= dict(forecasts=int(x[:, m, d, 0].sum()), refresh_hours=24, period="test")
            row |= dict(test_start="2025-04-01", test_end="2026-05-08", levels=103)
            for q in (25, 50, 75):
                row[f"site_crps_p{q}_pct"] = np.percentile(site[m, d, 0], q)
            for k, metric in enumerate(METRICS):
                row[f"{metric}_pct"] = site[m, d, k].mean()
                row[f"{metric}_lo95"], row[f"{metric}_hi95"] = lo[k], hi[k]
            rows.append(row)
    return pd.DataFrame(rows)


def daytypes(key, a):
    """CRPS by lead day, week and type of target date in the first 24 hours."""
    with np.load(SCORES / f"{key}.npz") as f:
        crps, anchors = f["crps"].astype(float), f["anchors"]
    x = np.zeros((29, 77, 11, 2))
    for loss, b in zip(crps, anchors, strict=True):
        g = (b - anchors[0]) // (48 * 14)
        s = np.stack([np.isfinite(loss), np.nan_to_num(loss)], -1)
        x[g, :, :7] += s.reshape(77, 7, 48, 2).sum(2)
        t = np.arange(b, b + 48)
        kind = np.where(a["holiday"][t], 2, (a["weekday"][t] >= 5).astype(int))
        for i in np.unique(kind):
            x[g, :, 8 + i] += s[:, :48][:, kind == i].sum(1)
    x[:, :, 7] = x[:, :, :7].sum(2)
    return x


def comparisons(steps, a):
    keys = sorted({k for s in steps for k in s[:2]})
    x = {k: daytypes(f"timexer_{k}", a) for k in keys}
    other = {k: benchmark(f"timexer_{k}", "", a) for k in keys}
    w, labels, rows = draws(29), window_labels(a, 1440), []
    for d, lead in enumerate([*DAYS, *DAYTYPES]):
        n = x[keys[0]][:, :, d, 0]
        used = n.sum(0) > 0
        point = {k: 100 * v[:, used, d, 1].sum(0) / n.sum(0)[used] for k, v in x.items()}
        boot = {k: 100 * (w @ v[:, used, d, 1]) / (w @ n[:, used]) for k, v in x.items()}
        for group, members in groups(a).items():
            m = members[used]
            blocks = int((n[:, members].sum(1) > 0).sum())
            for base, key, added in steps:
                p0, p1 = point[base][m], point[key][m]
                row = dict(panel="main", model="TimeXer", reference=f"timexer_{base}")
                row |= dict(run=f"timexer_{key}", change=added, lead_window=lead, service=group)
                row |= dict(sites=int(m.sum()), forecasts=int(n[:, members].sum()), blocks=blocks)
                row |= dict(refresh_hours=24, test_start=labels["test_start"])
                row |= dict(test_end=labels["test_end"], levels=103)
                row |= dict(sites_improved=int((p1 < p0).sum()), sites_tied=int((p1 == p0).sum()))
                row |= dict(reference_crps_pct=p0.mean(), crps_pct=p1.mean())
                row["difference_pp"] = (p1 - p0).mean()
                r0, r1 = boot[base][:, m].mean(1), boot[key][:, m].mean(1)
                for name, v in [("reference_crps", r0), ("crps", r1), ("difference", r1 - r0)]:
                    ci = np.quantile(v, [0.025, 0.975]) if blocks >= 8 else [np.nan, np.nan]
                    row[f"{name}_lo95"], row[f"{name}_hi95"] = ci
                if lead in DAYS:
                    for prefix, k in [("reference_", base), ("", key)]:
                        o = other[k].query("service == @group and lead_window == @lead").iloc[0]
                        for name in ("mae_pct", "coverage80_pct", "width80_pct"):
                            row[prefix + name] = o[name]
                rows.append(row)
    return pd.DataFrame(rows)


def check(a):
    """The original seasonal autoregression, refitted and rescored here, against Table 1."""
    new = benchmark("sarima_base", "Seasonal autoregression", a)
    old = pd.read_csv(PUBLISHED / "benchmark_by_service.csv").query("method == 'cpu_sarima'")
    assert list(new) == list(old) and len(new) == len(old) == 32
    order = ["service", "lead_window"]
    new, old = new.sort_values(order), old.sort_values(order)
    numbers = [c for c in new if c.endswith(("_pct", "_lo95", "_hi95")) or c == "forecasts"]
    gap = np.abs(new[numbers].to_numpy() - old[numbers].to_numpy()).max()
    print("Largest difference from 32 published SARIMA rows:", gap)
    assert gap < 0.005


def main(inputs):
    a = load("main")
    check(a)
    out = HOME / "data"
    out.mkdir(exist_ok=True)
    rows = [benchmark("sarima", "SARIMA, order chosen on validation", a)]
    if inputs:
        rows.append(benchmark("timexer_history", "TimeXer", a))
    table = pd.concat(rows, ignore_index=True)
    table.to_csv(out / "benchmark_added.csv", index=False, float_format="%.8g")
    week = table.query("service == 'All' and lead_window in ['day_1', 'day_7', 'week']")
    print(week[["label", "lead_window", "crps_pct", "crps_lo95", "crps_hi95", "mae_pct"]].round(2))
    steps = [s for s in STEPS if set(s[:2]) <= set(inputs)]
    if steps:
        c = comparisons(steps, a)
        c.to_csv(out / "inputs_added.csv", index=False, float_format="%.8g")
        cols = ["reference", "run", "reference_crps_pct", "crps_pct", "difference_pp"]
        cols += ["difference_lo95", "difference_hi95", "sites_improved"]
        print(c.query("service == 'All' and lead_window == 'week'")[cols].round(3).to_string())


if __name__ == "__main__":
    main(sys.argv[1:])
