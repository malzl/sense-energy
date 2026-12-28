"""Second step of clinical_sites.py: do the other clinical sites that react strongly to cold behave like buildings with electric heating?

Sites are divided by their measured reaction in the estimation period only (June 2023 to January 2025, November to March, realised
temperature, same month and kind of day): strong = at least 3% of mean demand for each deg C colder. Then, for the later test period:
1. reaction to cold by time of day, 2. change of the quantiles in the winter of 2010 to 2011, 3. readings below the quantiles on the
coldest days, 4. weight of the sites in the demand of all sites. Intervals: exponential weights on trusts (1, 2) or fortnights (3).
Exploratory, 28 December 2026.

    python clinical_heating.py        writes clinical_heating.csv, clinical_heating_day.csv and clinical_heating_quantiles.csv (groups only)
"""

import numpy as np
import pandas as pd
from daily_quantiles import days, get, observed
from full_distribution import P, intervals, subsets
from outside_range import frame, panel, weather, weights
from scenario_base import HALF, HOME, PRIVATE, RAM, era5

STRONG = 3.0
LABEL = {
    (0, 0): "acute",
    (1, 0): "other inpatient, weak",
    (1, 1): "other inpatient, strong",
    (2, 0): "other clinical, weak",
    (2, 1): "other clinical, strong",
}


def reaction(a, first, last):
    """Rise of demand (% of mean demand of the site) for each deg C colder: daily mean [site] and by half-hour [48, site]."""
    t, _, start = era5(a)
    y = 100 * a["y"][first:last] / a["scale"]
    n = len(y) // 48 * 48
    skip = int(-first % 48)
    y = y[skip : skip + (n - 48)].reshape(-1, 48, 77)
    at = first + skip + 48 * np.arange(len(y))
    wall = pd.DatetimeIndex(a["wall"][at])
    h = ((a["utc"][at] - start) // (2 * HALF)).astype(int)
    T = np.stack([t[h + k] for k in range(24)]).mean(0)
    use = (
        np.isin(wall.month, (11, 12, 1, 2, 3))
        & ~(((wall.month == 12) & (wall.day >= 21)) | ((wall.month == 1) & (wall.day <= 4)))
        & (a["holiday"][at] == 0)
    )
    kind = np.select([wall.dayofweek == 5, wall.dayofweek == 6], [1, 2], 0)
    code = pd.factorize(wall.year * 1000 + wall.month * 10 + kind)[0]
    num, den, cnt = np.zeros((48, 77)), np.zeros((48, 77)), np.zeros(77)
    dn, dd = np.zeros(77), np.zeros(77)
    for c in np.unique(code[use]):
        k = use & (code == c)
        v, x = y[k], np.where(np.isfinite(y[k]).all(1), T[k], np.nan)
        x = x - np.nanmean(x, 0)
        v = np.where(np.isfinite(x)[:, None], v, np.nan)
        v = v - np.nanmean(v, 0)
        num -= np.nansum(v * x[:, None], 0)
        den += np.nansum(x**2, 0)
        dn -= np.nansum(np.nanmean(v, 1) * x, 0)
        dd += np.nansum(x**2, 0)
        cnt += np.isfinite(x).sum(0)
    return np.where(cnt >= 40, dn / dd, np.nan), num / den, cnt


def trust_interval(v, k, trust, draws=2000):
    """Mean over sites and its 95% interval over trusts."""
    k = k & np.isfinite(v)
    w = np.random.default_rng(4).exponential(size=(draws, trust.max() + 1))[:, trust[k]]
    return v[k].mean(), *np.percentile((w @ v[k]) / w.sum(1), [2.5, 97.5])


def main():
    a, s = panel(), None
    s, g = a["split"], np.asarray(a["service"])
    trust = pd.factorize(a["trust"])[0]
    early, _, n1 = reaction(a, int(s[0]), int(s[1]))
    late, shape, n2 = reaction(a, int(s[4]), int(s[-1]))
    known = np.isfinite(early)
    print(
        "sites with a classification",
        known.sum(),
        "| reaction in both periods, rank correlation",
        pd.Series(early).corr(pd.Series(late), method="spearman").round(2),
    )
    kind = np.array(
        [
            LABEL[(int(q), int(e >= STRONG) if q else 0)]
            for q, e in zip(g, np.nan_to_num(early), strict=False)
        ]
    )
    kind[~known & (g > 0)] = "unknown"
    t = pd.read_parquet(PRIVATE / "clinical_sites.parquet").assign(
        kind=kind, early=early, late=late, trust_j=trust
    )
    t.to_parquet(PRIVATE / "clinical_sites.parquet")
    rows, by_day = [], []
    share = 100 * a["scale"] / a["scale"].sum()
    for name in dict.fromkeys([*LABEL.values(), "unknown"]):
        k = kind == name
        if not k.sum():
            continue
        q = t[k]
        fuel = q.heat_per_m2
        rows.append(
            (
                name,
                k.sum(),
                q.trust_j.nunique(),
                share[k].sum(),
                *trust_interval(early, k, trust),
                *trust_interval(late, k, trust),
                *(
                    x
                    for c in ("w2010_50", "w2010_99", "c2018_99", "s2026_99")
                    for x in trust_interval(q_all(t, c), k, trust)
                ),
                (fuel < 20).sum(),
                (fuel >= 20).sum(),
                fuel.isna().sum(),
            )
        )
        for h in range(48):
            by_day.append((name, h / 2, *trust_interval(shape[h], k, trust)))
    cols = (
        ["kind", "sites", "trusts", "share_of_demand"]
        + [
            f"{c}{x}"
            for c in ("early", "late", "w2010_50", "w2010_99", "c2018_99", "s2026_99")
            for x in ("", "_lo", "_hi")
        ]
        + ["no_fuel", "fuel", "no_return"]
    )
    r = pd.DataFrame(rows, columns=cols)
    r.to_csv(HOME / "clinical_heating.csv", index=False)
    d = pd.DataFrame(by_day, columns=["kind", "hour", "rise", "lo", "hi"])
    d.to_csv(HOME / "clinical_heating_day.csv", index=False)
    pd.set_option("display.width", 250)
    print(r.round(1).T.to_string())
    print(
        d[d.hour.isin([0, 3, 5, 6, 7, 8, 10, 12, 15, 18, 21])]
        .pivot(index="hour", columns="kind", values="rise")
        .round(1)
        .to_string()
    )
    whole = {
        c: 100 * (t[c] * t.scale)[(g == 2)].sum() / (t[c] * t.scale).sum()
        for c in ("w2010_50", "w2010_99")
    }
    print(
        "share of other clinical sites in the total change in kWh (%)",
        {k: round(v) for k, v in whole.items()},
    )
    top = t[t.group.eq(2)].sort_values("w2010_99", ascending=False)
    print(
        "strong among the ten sites with the largest change",
        (top.kind.head(10) == "other clinical, strong").sum(),
        "| without the strong sites, mean change of the 99% quantile",
        t[t.group.eq(2) & ~t.kind.eq("other clinical, strong")].w2010_99.mean().round(1),
        "median",
        t[t.group.eq(2) & ~t.kind.eq("other clinical, strong")].w2010_99.median().round(1),
    )

    # Change of every quantile of the daily peak for the kinds of sites, intervals over trusts.
    q0, out = get(a, "base", "issued"), []
    for name in ("w2010", "s2026"):
        v = (get(a, "base", name) - q0)[..., 1, :]
        keep = next(
            k for _, what, k in subsets(a, frame(a), name) if what == "extreme"
        ) & np.isfinite(v[..., 0])
        site = (
            np.where(keep[..., None], v, 0).sum((0, 2)) / np.maximum(keep.sum((0, 2)), 1)[:, None]
        )
        for label in LABEL.values():
            for j, p in enumerate(P):
                out.append((name, label, p, *trust_interval(site[:, j], kind == label, trust)))
    pd.DataFrame(out, columns=["scenario", "kind", "level", "change", "lo", "hi"]).to_csv(
        HOME / "clinical_heating_quantiles.csv", index=False
    )

    # Readings against quantiles on the coldest 5% of winter days of the test period: daily peak (Base) and half-hours (Large).
    f, w = frame(a), weights()
    Tr, winter = days(a, weather("realised")["temp"]), np.isin(f["month"], (12, 1, 2))
    x = np.where(winter, Tr, np.nan).transpose(1, 0, 2).reshape(77, -1)
    cold = winter & (np.nanquantile(x, 0.1, axis=1)[None, :, None] > Tr)
    obs, q = observed(a)[..., 1], get(a, "base", "issued")[..., 1, :]
    at = [int(np.abs(P - p).argmin()) for p in (0.1, 0.5, 0.9, 0.99)]
    hit = (obs[..., None] <= q[..., at]).astype(float)
    print(
        "coldest 10% of winter days, share of measured daily peaks below the 10, 50, 90, 99% quantile (Base)"
    )
    for name in (
        "other clinical, strong",
        "other clinical, weak",
        "other inpatient, weak",
        "acute",
    ):
        for label, keep in (("coldest", cold), ("other", winter & ~cold)):
            k = keep & (kind == name)[None, :, None] & np.isfinite(obs + q[..., 0])
            z = 100 * intervals(hit, k, f["block"], w)
            print(
                f"{name:26s}{label:8s} n={k.sum():5d}",
                " | ".join(f"{m:.0f} [{lo:.0f}, {hi:.0f}]" for m, lo, hi in z),
            )
    assert RAM.exists()


def q_all(t, c):
    return t[c].to_numpy(float)


if __name__ == "__main__":
    main()
