"""Levels and paired contrasts for the hospital site-level comparison with reconciled margins.

    .venv/bin/python code/scripts/icml_scout/tomo_variants_report.py --tag _full

Scores are in units of the site's mean half-hourly import (x100). Site score = mean over its scored days; panel
score = mean over sites. Intervals: 3,999 draws of 14-day date blocks, the same blocks for every site. Relative
changes divide the paired difference (and its interval ends) by the panel level of the reference.
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from tomo_lib import OUT, V2  # noqa: E402

METRICS = [
    "step_crps",
    "cov80",
    "energy_score",
    "variogram",
    "peak_q",
    "energy_q",
    "trough_q",
    "peak",
    "shaved",
    "ramp",
    "range",
    "broad",
    "excess",
    "peak4h",
    "tpeak",
    "energy",
    "trough",
]


def paired(s, a, b, metric, draws=3999, seed=3):
    wa = s[s.method == a].pivot(index="j", columns="day", values=metric)
    wb = s[s.method == b].pivot(index="j", columns="day", values=metric).reindex_like(wa)
    d, ref = (wa - wb).to_numpy(), wb.to_numpy()
    est, level = np.nanmean(np.nanmean(d, axis=1)), np.nanmean(np.nanmean(ref, axis=1))
    days = wa.columns.to_numpy()
    block = ((days - days.min()) / np.timedelta64(14, "D")).astype(int)
    cols = [np.flatnonzero(block == i) for i in np.unique(block)]
    rng = np.random.default_rng(seed)
    out = np.empty(draws)
    for r in range(draws):
        pick = np.concatenate([cols[i] for i in rng.integers(0, len(cols), len(cols))])
        with np.errstate(invalid="ignore"):
            out[r] = np.nanmean(np.nanmean(d[:, pick], axis=1))
    lo, hi = np.quantile(out, [0.025, 0.975])
    return dict(
        metric=metric,
        a=a,
        b=b,
        level_b=100 * level,
        diff=100 * est,
        lo=100 * lo,
        hi=100 * hi,
        rel=100 * est / level,
        rel_lo=100 * lo / level,
        rel_hi=100 * hi / level,
        sites_better=float(np.mean(np.nanmean(d, axis=1) < 0)),
    )


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--name", default="base_c8192_test")
    p.add_argument("--tag", default="_full")
    args = p.parse_args()
    s = pd.read_parquet(OUT / f"scores_variants_{args.name}{args.tag}.parquet")
    cases = pd.read_parquet(OUT / "cache" / args.name / "cases.parquet")
    par = s[s.method == "_par"]  # noqa: F841
    s = s[s.method != "_par"].drop(columns=["s_implied", "s_hist", "rho_s"])
    s["j"], s["day"] = s.case.map(cases.j), s.case.map(cases.day)
    roster = pd.read_csv(V2 / "roster.csv").set_index("j")
    pd.set_option("display.width", 250)
    print(f"site-days {s.case.nunique()}, sites {s.j.nunique()}, days {s.day.nunique()}")
    lev = (s.groupby(["method", "j"])[METRICS].mean().groupby("method").mean() * 100).T
    lev.loc["cov80"] = lev.loc["cov80"]  # already a percentage after x100
    print(lev.round(2).to_string())
    lev.to_csv(OUT / f"levels_variants_{args.name}{args.tag}.csv")
    rows = []
    for a, b in (
        ("recon", "schaake"),
        ("tomo", "schaake"),
        ("schaake_recal", "schaake"),
        ("recon", "schaake_recal"),
        ("recon", "tomo"),
    ):
        for k in METRICS:
            if k == "cov80":
                continue
            rows.append(paired(s, a, b, k))
    for k in ("peak_q", "energy_q", "trough_q", "step_crps"):
        rows.append(paired(s, "recon", "head", k))
        rows.append(paired(s, "schaake", "head", k))
    pr = pd.DataFrame(rows)
    pr.to_csv(OUT / f"paired_variants_{args.name}{args.tag}.csv", index=False)
    print(pr.round(3).to_string(index=False))
    group = np.where(
        roster.acute,
        "acute hospital",
        np.where(roster.inpatient, "other inpatient", "other clinical"),
    )
    s["group"] = s.j.map(pd.Series(group, index=roster.index))
    s["chp"] = s.j.map(roster.chp).map(
        {True: "with on-site generation", False: "without on-site generation"}
    )
    rows = []
    for col in ("group", "chp"):
        for gname, gs in s.groupby(col):
            for k in ("peak_q", "shaved", "ramp", "trough", "energy_score"):
                r = paired(gs, "recon", "schaake", k, draws=1999)
                r.update(group=gname, sites=gs.j.nunique())
                rows.append(r)
    g = pd.DataFrame(rows)
    g.to_csv(OUT / f"groups_variants_{args.name}{args.tag}.csv", index=False)
    print(
        g[["group", "sites", "metric", "level_b", "rel", "rel_lo", "rel_hi", "sites_better"]]
        .round(2)
        .to_string(index=False)
    )


if __name__ == "__main__":
    main()
