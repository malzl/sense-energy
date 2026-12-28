"""The test of new_hospital.py for the causal machine learning models: one trust is left out at a time.

    python new_hospital_ml.py K     trust K = 0..17, several can run at the same time (THREADS=2 each)
    python new_hospital_ml.py       table over all trusts

Double machine learning and the causal forest learn from all readings of the other trusts, residuals included. The
forest can use the traits of the new hospital (size, energy use, gas share, build year, location), the regression cannot.
"""

import sys

import numpy as np
import pandas as pd
from counterfactual import (
    PARTS,
    by_group,
    contrast,
    doses,
    double_ml,
    forest,
    numbers,
    residuals,
    table,
)
from new_hospital import SEASONS
from scenario_base import HOME, four, panel


def fold(k):
    a = panel()
    grp, trust = four(a), pd.factorize(a["trust"])[0]
    _, d = table(a)
    tr = numbers(a, grp)
    valid = (
        d["use"]
        & np.isfinite(d["T"])
        & np.isfinite(d["L"])
        & np.isfinite(d["S"])
        & np.isfinite(d["y"])
        & np.isfinite(d["peak"])
    )
    new = trust == k
    train = valid & ~new[None]
    X = doses(d)
    res = residuals(d, X, train, ("y", "peak"))
    rows = []
    for outcome in ("y", "peak"):
        f = {
            "regression": by_group(d, X, train, grp, outcome),
            "double ML": double_ml(d, X, train, grp, outcome, res[outcome]),
            "causal forest": forest(d, X, train, grp, outcome, res[outcome], tr),
        }
        for season, y in SEASONS:
            at, c = contrast(d, dict(measured=d[outcome]) | f, valid & new[None], season, y)
            if len(at):
                t = pd.DataFrame(c).assign(site=at[:, 1]).groupby("site").mean().reset_index()
                rows += [
                    (outcome, season, y, m, j, k, grp[j], w, v)
                    for m in f
                    for j, w, v in zip(t.site, t.measured, t[m], strict=False)
                ]
    PARTS.mkdir(exist_ok=True, mode=0o700)
    pd.DataFrame(
        rows,
        columns=[
            "outcome",
            "season",
            "year",
            "estimator",
            "site",
            "trust",
            "group",
            "measured",
            "predicted",
        ],
    ).to_csv(PARTS / f"new_{k}.csv", index=False)
    print("trust", k, "done", flush=True)


def collect():
    t = pd.concat([pd.read_csv(PARTS / f"new_{k}.csv") for k in range(18)])
    draws = np.random.default_rng(6).multinomial(18, np.ones(18) / 18, 2000)
    rows = []
    for (o, s, m), u in t.groupby(["outcome", "season", "estimator"], sort=False):
        for name, sel in (("Without acute CHP", u.group != 1), ("Acute, with CHP", u.group == 1)):
            v = u[sel].groupby(["site", "trust"])[["measured", "predicted"]].mean().reset_index()
            e = (v.measured - v.predicted).to_numpy()
            b = draws[:, v.trust] / np.maximum(draws[:, v.trust].sum(1), 1)[:, None]
            rows.append(
                (
                    o,
                    s,
                    m,
                    name,
                    len(v),
                    v.measured.mean(),
                    v.predicted.mean(),
                    *np.percentile(b @ e, [2.5, 97.5]),
                    np.abs(e).mean(),
                    *np.percentile(b @ np.abs(e), [2.5, 97.5]),
                    np.abs(v.measured).mean(),
                )
            )
    r = pd.DataFrame(
        rows,
        columns=[
            "outcome",
            "season",
            "estimator",
            "group",
            "sites",
            "measured",
            "predicted",
            "miss_lo",
            "miss_hi",
            "error",
            "error_lo",
            "error_hi",
            "error_no_reaction",
        ],
    )
    r.to_csv(HOME / "new_hospital_ml.csv", index=False)
    print(r.round(1).to_string())


if __name__ == "__main__":
    fold(int(sys.argv[1])) if len(sys.argv) > 1 else collect()
