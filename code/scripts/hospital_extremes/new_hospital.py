# ruff: noqa: B023
"""Can the relation between temperature and demand be used at a hospital that it has not seen?

The slopes of a clinical group are estimated without one hospital, without its whole trust, or without its trust and the
season that is predicted. They then predict how much higher demand is on the hottest (coldest) 5% of days of that
hospital than on its other days of the same month and type of day. Compared with: slopes from all other seasons with
the hospital included, slopes from its own other seasons only, and no reaction at all.
Site values stay in memory. The output holds groups only.
"""

import numpy as np
import pandas as pd
from counterfactual import contrast, table
from response import curve
from scenario_base import HOME, four, panel

SEASONS = [("summer", y) for y in (2023, 2024, 2025)] + [("winter", y) for y in (2024, 2025, 2026)]
MONTHS = {"summer": (6, 7, 8), "winter": (12, 1, 2)}
RIDGE = 1e-6


def main():
    a = panel()
    grp, trust = four(a), pd.factorize(a["trust"])[0]
    _, d = table(a)
    valid = d["use"] & np.isfinite(d["T"]) & np.isfinite(d["y"]) & np.isfinite(d["peak"])
    X = curve(d["T"]).astype(float)
    p = X.shape[-1]
    year = d["year"] + (d["month"] == 12)
    # Part of the record: 0 = other months, 1.. = the six seasons. Cells never cross parts or sites, so sums add up.
    part = np.zeros(valid.shape, int)
    for k, (s, y) in enumerate(SEASONS, 1):
        part[np.isin(d["month"], MONTHS[s]) & ((year if s == "winter" else d["year"]) == y)] = k
    code = pd.factorize(d["cell"][valid])[0]
    n = np.bincount(code)
    down = lambda v: v - (np.bincount(code, v) / n)[code]  # noqa: E731
    x = np.column_stack([down(X[valid][:, q]) for q in range(p)])
    key = d["site"][valid] * 7 + part[valid]
    rows = []
    print(
        "sites per group",
        np.bincount(grp),
        "trusts per group",
        [len(np.unique(trust[grp == g])) for g in range(4)],
    )
    for outcome in ("y", "peak"):
        z = down(d[outcome][valid].astype(float))
        A = np.stack(
            [np.bincount(key, x[:, i] * x[:, j], 77 * 7) for i in range(p) for j in range(p)], -1
        ).reshape(77, 7, p, p)
        C = np.stack([np.bincount(key, x[:, i] * z, 77 * 7) for i in range(p)], -1).reshape(
            77, 7, p
        )
        solve = lambda sites, parts: np.linalg.lstsq(  # noqa: E731
            A[sites][:, parts].sum((0, 1)),
            C[sites][:, parts].sum((0, 1)),
            rcond=1e-9,  # noqa: B023
        )[0]  # noqa: B023, E731
        for k, (season, y) in enumerate(SEASONS, 1):
            others = np.array([q for q in range(7) if q != k])
            every = np.arange(7)
            f = {
                m: np.full(valid.shape, np.nan)
                for m in (
                    "other seasons, hospital included",
                    "own other seasons",
                    "other hospitals",
                    "other trusts",
                    "other trusts, other seasons",
                )
            }
            for j in range(77):
                same = grp == grp[j]
                pick = {
                    "other seasons, hospital included": (same, others),
                    "own other seasons": (np.arange(77) == j, others),
                    "other hospitals": (same & (np.arange(77) != j), every),
                    "other trusts": (same & (trust != trust[j]), every),
                    "other trusts, other seasons": (same & (trust != trust[j]), others),
                }
                for m, (s, q) in pick.items():
                    if s.any():
                        f[m][:, j] = X[:, j] @ solve(np.flatnonzero(s), q)
            at, c = contrast(d, dict(measured=d[outcome]) | f, valid, season, y)
            t = pd.DataFrame(c).assign(site=at[:, 1]).groupby("site").mean().reset_index()
            for m in f:
                rows += [
                    (outcome, season, y, m, j, w, v)
                    for j, w, v in zip(t.site, t.measured, t[m], strict=False)
                ]
    t = pd.DataFrame(
        rows, columns=["outcome", "season", "year", "scheme", "site", "measured", "predicted"]
    )
    t["group"], t["trust"] = grp[t.site], trust[t.site]
    t = t[np.isfinite(t.predicted) & np.isfinite(t.measured)]
    rng = np.random.default_rng(6)
    draws = rng.multinomial(18, np.ones(18) / 18, 2000)
    out = []
    for (outcome, season, scheme), u in t.groupby(["outcome", "season", "scheme"], sort=False):
        for name, sel in (
            ("Without acute CHP", u.group != 1),
            ("Acute, without CHP", u.group == 0),
            ("Acute, with CHP", u.group == 1),
            ("Other inpatient", u.group == 2),
            ("Other clinical", u.group == 3),
        ):
            v = (
                u[sel].groupby(["site", "trust"])[["measured", "predicted"]].mean().reset_index()
            )  # mean over seasons per hospital
            e = (v.measured - v.predicted).to_numpy()
            b = draws[:, v.trust] / np.maximum(draws[:, v.trust].sum(1), 1)[:, None]
            mae, none = np.abs(e), np.abs(v.measured.to_numpy())
            r = np.corrcoef(v.measured, v.predicted)[0, 1] if len(v) > 3 else np.nan
            out.append(
                (
                    outcome,
                    season,
                    scheme,
                    name,
                    len(v),
                    v.measured.mean(),
                    v.predicted.mean(),
                    e.mean(),
                    *np.percentile(b @ e, [2.5, 97.5]),
                    mae.mean(),
                    *np.percentile(b @ mae, [2.5, 97.5]),
                    none.mean(),
                    r,
                    np.quantile(mae, 0.9),
                )
            )
    o = pd.DataFrame(
        out,
        columns=[
            "outcome",
            "season",
            "scheme",
            "group",
            "sites",
            "measured",
            "predicted",
            "miss",
            "miss_lo",
            "miss_hi",
            "error",
            "error_lo",
            "error_hi",
            "error_no_reaction",
            "correlation",
            "error_90",
        ],
    )
    o.to_csv(HOME / "new_hospital.csv", index=False)
    pd.set_option("display.width", 250)
    print(o[o.group.isin(["Without acute CHP", "Acute, with CHP"])].round(1).to_string())


if __name__ == "__main__":
    main()
