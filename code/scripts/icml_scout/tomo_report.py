"""Tables for the site-level pilot: levels by coupling, paired differences with block-bootstrap intervals.

    .venv/bin/python code/scripts/icml_scout/tomo_report.py --name base_c8192_test --tag _full

Scores are in units of the site's mean half-hourly import (x100 in the tables). A site's score is the mean over its
scored days; the panel score is the mean over sites (equal site weight). Intervals: 3,999 draws of 14-day date
blocks, the same blocks for every site.

``tuned_ar`` is built here from the fixed-parameter AR(1) copulas: for each site and day, the parameter with the
lowest mean score over the site's EARLIER scored days (peak, energy and trough quantile scores, each divided by its
panel mean) is applied to that day. It is the history-tuned counterpart of ``implied_ar``.
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from tomo_lib import OUT, V2  # noqa: E402

METRICS = [
    "energy_score",
    "variogram",
    "peak",
    "energy",
    "trough",
    "ramp",
    "range",
    "peak4h",
    "excess",
    "shaved",
    "broad",
    "tpeak",
    "peak_q",
    "energy_q",
    "trough_q",
    "held_sum",
    "held_max",
    "held_min",
]


def add_tuned(s):
    grid = sorted(m for m in s.method.unique() if m.startswith("ar_"))
    g = s[s.method.isin(grid)]
    crit = sum(g[c] / g[c].mean() for c in ("peak_q", "energy_q", "trough_q"))
    g = g.assign(crit=crit)
    wide = g.pivot(index=["j", "day"], columns="method", values="crit").sort_index()
    rows = []
    for j, w in wide.groupby(level="j"):  # noqa: B007
        past = w.expanding().mean().shift(1)  # mean over earlier days only
        best = past.fillna(np.inf).idxmin(axis=1)
        best.iloc[0] = "ar_0.95"  # no earlier day: a fixed default
        rows.append(best)
    best = pd.concat(rows).rename("method").reset_index()
    tuned = best.merge(s, on=["j", "day", "method"], how="left").assign(method="tuned_ar")
    return pd.concat([s[~s.method.isin(grid)], tuned], ignore_index=True), best


def panel_mean(frame, metric):
    return frame.groupby("j")[metric].mean().mean()


def paired(s, a, b, metric, draws=3999, seed=3):
    wa = s[s.method == a].pivot(index="j", columns="day", values=metric)
    wb = s[s.method == b].pivot(index="j", columns="day", values=metric).reindex_like(wa)
    d, ref = (wa - wb).to_numpy(), wb.to_numpy()
    est = np.nanmean(np.nanmean(d, axis=1))
    level = np.nanmean(np.nanmean(ref, axis=1))
    days = wa.columns.to_numpy()
    block = ((days - days.min()) / np.timedelta64(14, "D")).astype(int)
    ids = np.unique(block)
    cols = [np.flatnonzero(block == i) for i in ids]
    rng = np.random.default_rng(seed)
    out = np.empty(draws)
    for r in range(draws):
        pick = np.concatenate([cols[i] for i in rng.integers(0, len(ids), len(ids))])
        with np.errstate(invalid="ignore"):
            out[r] = np.nanmean(np.nanmean(d[:, pick], axis=1))
    lo, hi = np.quantile(out, [0.025, 0.975])
    better = np.mean(np.nanmean(d, axis=1) < 0)
    return dict(
        metric=metric,
        a=a,
        b=b,
        level_b=100 * level,
        diff=100 * est,
        lo=100 * lo,
        hi=100 * hi,
        rel_pct=100 * est / level,
        sites_better=better,
    )


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--name", default="base_c8192_test")
    p.add_argument("--tag", default="_full")
    args = p.parse_args()
    s = pd.read_parquet(OUT / f"scores_{args.name}{args.tag}.parquet")
    cases = pd.read_parquet(OUT / "cache" / args.name / "cases.parquet")
    rho = s[s.method == "_rho"]
    s = s[s.method != "_rho"].drop(columns=["implied", "hist"])
    s["j"], s["day"] = s.case.map(cases.j), s.case.map(cases.day)
    s, best = add_tuned(s)
    roster = pd.read_csv(V2 / "roster.csv").set_index("j")
    group = np.where(
        roster.acute,
        "acute hospital",
        np.where(roster.inpatient, "other inpatient", "other clinical"),
    )
    s["group"] = s.j.map(pd.Series(group, index=roster.index))
    s["chp"] = s.j.map(roster.chp)
    pd.set_option("display.width", 250)
    print(f"site-days {s.case.nunique()}, sites {s.j.nunique()}, days {s.day.nunique()}")
    print(
        "implied parameter quantiles:",
        rho.implied.quantile([0.1, 0.25, 0.5, 0.75, 0.9]).round(3).tolist(),
        "| from history:",
        rho["hist"].quantile([0.1, 0.25, 0.5, 0.75, 0.9]).round(3).tolist(),
    )
    print("tuned_ar choices:", best.method.value_counts().head(6).to_dict())
    order = [
        "independent",
        "comonotone",
        "gauss_hist",
        "hist_ar",
        "tuned_ar",
        "schaake",
        "implied_ar",
        "tomo_schaake",
        "tomo_implied_ar",
        "head",
    ]
    levels = pd.DataFrame(
        {m: {k: 100 * panel_mean(s[s.method == m], k) for k in METRICS} for m in order}
    )
    print("\nLevels (equal site weight)")
    print(levels.round(2).to_string())
    levels.to_csv(OUT / f"levels_{args.name}{args.tag}.csv")
    rows = []
    for a, b in (
        ("tomo_implied_ar", "schaake"),
        ("implied_ar", "schaake"),
        ("tomo_implied_ar", "tuned_ar"),
        ("tomo_implied_ar", "implied_ar"),
        ("tomo_schaake", "schaake"),
        ("tomo_implied_ar", "comonotone"),
    ):
        for k in METRICS:
            rows.append(paired(s, a, b, k))
    for k in ("peak_q", "energy_q", "trough_q", "held_sum", "held_max", "held_min"):
        rows.append(paired(s, "tomo_implied_ar", "head", k))
        rows.append(paired(s, "schaake", "head", k))
    pr = pd.DataFrame(rows)
    pr.to_csv(OUT / f"paired_{args.name}{args.tag}.csv", index=False)
    print("\nPaired differences, a minus b (negative favours a)")
    print(pr.round(3).to_string(index=False))
    print("\nBy site group: tomo_implied_ar minus schaake, relative %")
    for col in ("group", "chp"):
        out = {}
        for gname, gs in s.groupby(col):
            out[f"{gname} (n={gs.j.nunique()})"] = {
                k: 100
                * (
                    panel_mean(gs[gs.method == "tomo_implied_ar"], k)
                    / panel_mean(gs[gs.method == "schaake"], k)
                    - 1
                )
                for k in (
                    "energy_score",
                    "peak",
                    "energy",
                    "trough",
                    "ramp",
                    "range",
                    "shaved",
                    "broad",
                    "excess",
                )
            }
        print(pd.DataFrame(out).round(1).to_string())


if __name__ == "__main__":
    main()
