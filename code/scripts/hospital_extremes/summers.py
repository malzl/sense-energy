"""Summer 2026 in other climates, a rarer summer, and hospitals that react more strongly to heat.

All values are changes of daily demand (% of the mean demand of the site) from the curve of the meter readings.
1. The hottest 5% of days of each site in 2026: their demand minus the demand on the same days without the warming
   since 1950 to 1969, and the change if the same days came in a climate 2, 3 or 4 deg C warmer than before industry.
   Each climate model gives its own change; the change depends on the month and on the place of a day in it.
2. A rarer summer: 20 years of 12 climate models at 1.5 deg C (today) and 2 deg C, 240 summers each. For each summer,
   demand on the hottest 5% of days minus demand on the other days of the same month.
3. What if: every site reacts to heat above 16 deg C like the strongest quarter of its group. Stands for more cooling.
"""

import sys

import numpy as np
import pandas as pd
from climate import Q, cells, load_window
from counterfactual import table
from response import ci, curve, fit, within
from scenario_base import FOUR, HOME, RAM, four, panel
from sites import reaction
from summer_2026 import summer

GROUPS = FOUR + ["All without acute CHP"]


def early(model, ij):
    """The same for 1950 to 1969 (fetch_nex_early.py), None while files are missing."""
    x, mon, year = [], [], []
    for k, y in enumerate(range(1950, 1970)):
        both = []
        for field in ("tasmax", "tasmin"):
            f = RAM / f"nex_early/{model}_{y}_{field}.npz"
            if not f.exists():
                return None
            with np.load(f) as z:
                v = z["x"][:, ij[0], ij[1]].astype("f")
                m = z["mon"]
            both.append(np.where(v == -32768, np.nan, v / 100))
        x.append((both[0] + both[1]) / 2)
        mon.append(m)
        year.append(np.full(len(m), k))
    return np.concatenate(x), np.concatenate(mon), np.concatenate(year)


def monthly(model, first, last, ij):
    """Daily mean temperature (mean of maximum and minimum) from June to August and its month, [day, site]."""
    out = []
    for year in (first + 9,):
        hi, mon = load_window(model, year, "tasmax", ij)
        lo, _ = load_window(model, year, "tasmin", ij)
        out.append(((hi + lo) / 2, mon))
    assert last == first + 19
    x, mon = out[0]
    n = len(x) // 20
    year = np.minimum(np.arange(len(x)) // n, 19)
    k = np.isin(mon, (6, 7, 8))
    return x[k], mon[k], year[k]


def coefficients(a, d, grp, valid, outcome, draws=1000):
    X = curve(d["T"])
    out = {}
    for g in range(4):
        ok = valid & (grp == g)[None]
        c = pd.factorize(d["cell"][ok])[0]
        b, B = fit(
            within(X[ok].astype(float), c),
            within(d[outcome][ok].astype(float), c)[:, None],
            d["block"][ok],
            draws,
        )
        out[g] = np.vstack([b[:, 0], B[:, :, 0]])
    return out


def pooled(per_site, grp, co, weight):
    """Mean over site-days for each group: per_site [site, part] are sums, weight the number of days. [group, draw]"""
    part = [per_site[grp == g].sum(0) @ co[g].T for g in range(4)]
    n = [weight[grp == g].sum() for g in range(4)]
    return [part[g] / n[g] for g in range(4)] + [
        sum(part[g] for g in (0, 2, 3)) / sum(n[g] for g in (0, 2, 3))
    ]


def main():
    a = panel()
    grp = four(a)
    _, d = table(a)
    valid = d["use"] & np.isfinite(d["T"]) & np.isfinite(d["y"])
    day, n = summer(a)
    T = n["T"]
    hot = np.quantile(T, 0.95, axis=0) < T
    ij = cells(a)
    w = pd.read_csv(RAM / "warming_levels.csv").pivot(index="model", columns="level", values="year")
    co = {o: coefficients(a, d, grp, valid, o) for o in ("y", "peak")}
    base = {}
    for m in w.index:
        base[m] = monthly(m, int(w.loc[m, 1.5]) - 9, int(w.loc[m, 1.5]) + 10, ij)
    # Place of each day of 2026 in its month: the 1.5 deg C window of the same model.
    rows = []
    cases = {"1950-1969": None, "2": 2.0, "3": 3.0, "4": 4.0}
    for name, level in cases.items():
        per_model = {o: [] for o in co}
        shift = []
        for m in w.index:
            if level is None:
                past = early(m, ij)
                if past is None:
                    continue
                x, mon, _ = past
            elif np.isfinite(w.loc[m, level]):
                first = int(w.loc[m, level]) - 9
                x, mon, _ = monthly(m, first, first + 19, ij)
            else:
                continue
            x0, mon0, _ = base[m]
            new = T.copy()
            for s in (6, 7, 8):
                q0, q1 = (
                    np.nanquantile(x0[mon0 == s], Q, axis=0),
                    np.nanquantile(x[mon == s], Q, axis=0),
                )
                i = n["month"][:, 0] == s
                for j in range(77):
                    new[i, j] += np.interp(T[i, j], q0[:, j], (q1 - q0)[:, j])
            shift.append((np.nanmean(new - T), np.nanmean((new - T)[hot])))
            dx = np.where(hot[..., None], curve(new) - curve(T), 0).sum(0)
            for o in co:
                per_model[o].append(pooled(dx, grp, co[o], hot.sum(0)))
        if not shift:
            print("no models yet for", name)
            continue
        s = np.array(shift)
        for o in co:
            z = np.array(per_model[o])  # [model, group, draw]
            for g, label in enumerate(GROUPS):
                mid = np.median(z[:, g, 0])
                mix = z[:, g, 1:].ravel()  # climate models and fortnights together
                rows.append(
                    (
                        name,
                        o,
                        label,
                        len(z),
                        np.median(s[:, 0]),
                        np.median(s[:, 1]),
                        mid,
                        *ci(mix),
                        z[:, g, 0].min(),
                        z[:, g, 0].max(),
                    )
                )
    t = pd.DataFrame(
        rows,
        columns=[
            "climate",
            "outcome",
            "group",
            "models",
            "warming_summer",
            "warming_hot",
            "change",
            "lo",
            "hi",
            "model_min",
            "model_max",
        ],
    )
    t.to_csv(HOME / "summer_2026_climates.csv", index=False)
    print(t.round(1).to_string())

    # 2. Rarer summers. Contrast against the other days of the same month, for 2026 and for each summer of the models.
    def contrast(x, month, year):
        out, heat = [], []
        for y in np.unique(year):
            i = year == y
            v, mm = x[i], month[i]
            h = v > np.nanquantile(v, 0.95, axis=0)
            f = curve(v)
            ref = np.zeros_like(f)
            for s in np.unique(mm):
                k = mm == s
                r = ~h[k]
                ref[k] = (f[k] * r[..., None]).sum(0) / np.maximum(r.sum(0), 1)[:, None]
            out.append(np.where(h[..., None], f - ref, 0).sum(0))
            heat.append((np.nanmean(np.where(h, v, np.nan)), h.sum(0)))
        return np.array(out), heat

    real, heat = contrast(T, n["month"][:, 0], np.zeros(len(T)))
    t26 = heat[0][0]
    print("2026 hottest days", round(float(t26), 2))
    rare, many = [], []
    for level in (1.5, 2.0):
        hs, cs = [], {o: [] for o in co}
        for m in w.index:
            x, mon, year = (
                base[m]
                if level == 1.5
                else monthly(m, int(w.loc[m, level]) - 9, int(w.loc[m, level]) + 10, ij)
            )
            c, h = contrast(x, mon, year)
            for k in range(len(c)):
                hs.append(h[k][0])
                for o in co:
                    cs[o].append(pooled(c[k], grp, co[o], h[k][1])[4])
        hs = np.array(hs)
        print(
            f"level {level}: {len(hs)} summers, hottest-day temperature median {np.median(hs):.1f}, 1 in 10 {np.quantile(hs, 0.9):.1f}, 1 in 100 {np.quantile(hs, 0.99):.1f}, maximum {hs.max():.1f}; summers as hot as 2026: {(hs >= t26).sum()} of {len(hs)}"
        )
        many.append(
            pd.DataFrame(
                {"climate": level, "temperature": hs, **{o: np.array(cs[o])[:, 0] for o in co}}
            )
        )
        for o in co:
            z = np.array(cs[o])
            for lab, p in (("median", 0.5), ("1 in 10", 0.9), ("1 in 100", 0.99)):
                near = np.argsort(abs(hs - np.quantile(hs, p)))[:5]
                rare.append(
                    (level, o, lab, np.quantile(hs, p), z[near, 0].mean(), *ci(z[near, 1:].mean(0)))
                )
    for o in co:
        z = pooled(real[0], grp, co[o], heat[0][1])[4]
        rare.append(("summer 2026", o, "", t26, z[0], *ci(z[1:])))
    r = pd.DataFrame(
        rare, columns=["climate", "outcome", "summer", "temperature", "contrast", "lo", "hi"]
    )
    r.to_csv(HOME / "rare_summers.csv", index=False)
    pd.concat(many).to_csv(HOME / "simulated_summers.csv", index=False)
    print(r.round(1).to_string())

    # 3. What if every site reacts like the strongest quarter of its group?
    rows = []
    for o in ("mean", "peak"):
        B = reaction(a, o)
        C = B.copy()
        for g in range(4):
            i = np.flatnonzero(grp == g)
            if g == 0:  # three sites only
                continue
            s = B[i, 3] * 4 + B[i, 4] * 4  # rise from 16 to 24 deg C
            top = i[s >= np.quantile(s, 0.75)]
            C[i, 3:] = np.maximum(B[i, 3:], B[top, 3:].mean(0))
        for case, b in (("today", B), ("strongest quarter", C)):
            z = np.einsum("jk,jk->j", real[0], b)
            for g, label in enumerate(GROUPS):
                i = grp == g if g < 4 else grp != 1
                rows.append((o, case, label, z[i].sum() / heat[0][1][i].sum()))
    q = pd.DataFrame(rows, columns=["outcome", "case", "group", "contrast"]).pivot(
        index=["outcome", "group"], columns="case", values="contrast"
    )
    q.to_csv(HOME / "more_cooling.csv")
    print(q.round(1).to_string())
    assert sys


if __name__ == "__main__":
    main()
