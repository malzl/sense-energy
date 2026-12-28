"""Can one summer of readings show whether demand keeps rising in heat that a site has never had before?

Test: slope of daily demand above the earlier maximum temperature of each site, from the readings of one summer only,
within site, month and type of day. Two truths are compared: the slope above 20 deg C continues, or it is zero there.
1. Simulation for summer 2026: real 2026 weather and calendar, known truth, and the residuals of an earlier summer
   (all sites and days together, so that common shocks and serial dependence stay), moved by up to 21 days.
2. Rehearsal: the same test for summer 2025, with the maximum of the readings before June 2025.
"""

import numpy as np
import pandas as pd
from counterfactual import table
from response import ci, curve, fit, within
from scenario_base import HOME, four, panel
from summer_2026 import summer


def parts(T, limit):
    """Slopes from 12 to 16, 16 to 20, 20 to the earlier maximum, and above it."""
    top = np.maximum(limit, 20.5)
    return np.stack(
        [
            np.clip(T, 12, 16) - 12,
            np.clip(T, 16, 20) - 16,
            np.clip(T, 20, top) - 20,
            np.maximum(T - top, 0),
        ],
        -1,
    )


def slope(X, y, cell, ok):
    c = pd.factorize(cell[ok])[0]
    x, z = within(X[ok].astype(float), c), within(y[ok].astype(float), c)
    return np.linalg.lstsq(x, z, rcond=None)[0]


def main():
    a = panel()
    grp = four(a)
    _, d = table(a)
    valid = d["use"] & np.isfinite(d["T"]) & np.isfinite(d["y"])
    day, n = summer(a)
    limit = np.nanmax(np.where(valid, d["T"], np.nan), 0)
    sites = grp != 1
    X = curve(d["T"])
    print(
        "site-days above the earlier maximum in 2026",
        int((n["T"] > limit)[:, sites].sum()),
        "on",
        int((n["T"] > limit)[:, sites].any(1).sum()),
        "dates",
    )
    rows = []
    for outcome in ("y", "peak"):
        beta = np.zeros((77, 5))
        resid = np.full(d["y"].shape, np.nan)
        for g in (0, 2, 3):
            ok = valid & (grp == g)[None]
            c = pd.factorize(d["cell"][ok])[0]
            b = fit(
                within(X[ok].astype(float), c),
                within(d[outcome][ok].astype(float), c)[:, None],
                d["block"][ok],
                2,
            )[0][:, 0]
            beta[grp == g] = b
            resid[ok] = within(d[outcome][ok].astype(float), c) - within(X[ok].astype(float), c) @ b
        go = (curve(n["T"]) * beta).sum(-1)
        stop = (curve(np.minimum(n["T"], limit)) * beta).sum(-1)
        Z = parts(n["T"], limit)
        est = {"continues": [], "stops": []}
        start = {
            y: int(np.flatnonzero((d["year"][:, 0] == y) & (d["month"][:, 0] == 6))[0])
            for y in (2023, 2024, 2025)
        }
        for _y, s0 in start.items():
            for move in range(-21, 22, 3):
                e = resid[s0 + move : s0 + move + 92]
                ok = n["use"] & np.isfinite(e) & sites[None]
                for k, f in (("continues", go), ("stops", stop)):
                    est[k].append(slope(Z, f + np.nan_to_num(e), n["cell"], ok)[3])
        for k, v in est.items():
            v = np.array(v)
            print(
                f"{outcome} truth {k}: estimated slope above the maximum, mean {v.mean():+.2f}, 2.5 to 97.5% {np.percentile(v, 2.5):+.2f} to {np.percentile(v, 97.5):+.2f}, by summer of the residuals",
                [f"{v[15 * i : 15 * i + 15].mean():+.2f}" for i in range(3)],
            )
            rows.append((outcome, k, v.mean(), *np.percentile(v, [2.5, 97.5])))
        cut = np.percentile(est["stops"], 97.5)
        print(
            f"{outcome} share of simulations that detect a continued rise: {np.mean(np.array(est['continues']) > cut):.2f}"
        )
        # Rehearsal with 2025
        before = valid & (d["t"] < start[2025])
        lim = np.nanmax(np.where(before, d["T"], np.nan), 0)
        ok = valid & (d["year"] == 2025) & np.isin(d["month"], (6, 7, 8)) & sites[None]
        c = pd.factorize(d["cell"][ok])[0]
        b, B = fit(
            within(parts(d["T"], lim)[ok].astype(float), c),
            within(d[outcome][ok].astype(float), c)[:, None],
            d["block"][ok],
            2000,
        )
        lo, hi = ci(B[:, :, 0])
        w, W = fit(
            within(parts(d["T"], lim)[ok].astype(float), c),
            within(d[outcome][ok].astype(float), c)[:, None],
            d["t"][ok] // 7,
            2000,
        )
        print(
            f"{outcome} rehearsal 2025: 16-20 {b[1, 0]:+.2f}, 20 to the maximum {b[2, 0]:+.2f} [{lo[2]:+.2f}, {hi[2]:+.2f}], above it {b[3, 0]:+.2f} [{lo[3]:+.2f}, {hi[3]:+.2f}] (weeks: [{ci(W[:, 3, 0])[0]:+.2f}, {ci(W[:, 3, 0])[1]:+.2f}]), site-days above",
            int(((d["T"] > lim) & ok).sum()),
            "dates",
            int(((d["T"] > lim) & ok).any(1).sum()),
        )
        rows.append((outcome, "rehearsal 2025", b[3, 0], lo[3], hi[3]))
    pd.DataFrame(rows, columns=["outcome", "case", "slope", "lo", "hi"]).to_csv(
        HOME / "power_2026.csv", index=False
    )


if __name__ == "__main__":
    main()
