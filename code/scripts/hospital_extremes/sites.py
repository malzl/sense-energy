"""Reaction of each site to heat and cold in the meter readings, and what goes with it.

Daily demand (% of the mean demand of the site) against realised daily mean temperature, compared within
site, month and type of day: change per deg C above 16 and below 12 deg C. Standard errors come from
fortnights. The estimates are shrunk towards the mean of their group, because raw values of single sites are
noisy. Site rows are private. The printed and exported tables hold groups and correlations only.
"""

import numpy as np
import pandas as pd
from response import PARTS, curve, hinge, within
from scenario_base import GROUPS, HALF, HOME, PRIVATE, ROOT, era5, panel
from scipy.stats import rankdata, spearmanr


def daily(a):
    t, sun, start = era5(a)
    h = (a["utc"] - start) / (2 * HALF)
    lo = np.floor(h).astype(int).clip(0, len(t) - 2)
    w = (h - lo)[:, None]
    n = len(a["wall"]) // 48
    T = (t[lo] * (1 - w) + t[lo + 1] * w).reshape(n, 48, 77)
    y = (100 * a["y"] / a["scale"]).reshape(n, 48, 77)
    day = pd.DatetimeIndex(a["wall"][::48])
    hol = a["holiday"][::48] > 0
    use = ~hol & ~((day.month == 12) & (day.day >= 21)) & ~((day.month == 1) & (day.day <= 4))
    kind = np.maximum(day.weekday - 4, 0)
    return day, use, kind, T, y


def slopes(a, first=0, last=None, outcome="mean"):
    day, use, kind, T, y = daily(a)
    v = y.mean(1) if outcome == "mean" else y.max(1)
    X = T.mean(1)
    rows = []
    for j in range(77):
        ok = use & np.isfinite(v[:, j]) & np.isfinite(X[:, j])
        ok[:first] = False
        ok[len(ok) if last is None else last :] = False
        g = pd.factorize((day.year * 1000 + day.month * 10 + kind)[ok])[0]
        x, z = within(hinge(X[ok, j]), g), within(v[ok, j].astype(float), g)
        beta = np.linalg.lstsq(x, z, rcond=None)[0]
        e = z - x @ beta
        block = np.flatnonzero(ok) // 14
        S = np.zeros((3, 3))
        for k in np.unique(block):
            s = x[block == k].T @ e[block == k]
            S += np.outer(s, s)
        if np.linalg.cond(x.T @ x) > 1e8:  # no readings in one of the seasons
            rows.append((j, *[np.nan] * 6, ok.sum(), 0, 0))
            continue
        inv = np.linalg.inv(x.T @ x)
        se = np.sqrt(np.diag(inv @ S @ inv))
        rows.append(
            (
                j,
                -beta[0],
                se[0],
                beta[1],
                se[1],
                beta[2],
                se[2],
                ok.sum(),
                (X[ok, j] > 16).sum(),
                (X[ok, j] > 20).sum(),
            )
        )
    return pd.DataFrame(
        rows,
        columns=[
            "j",
            "cold",
            "cold_se",
            "mild",
            "mild_se",
            "heat",
            "heat_se",
            "days",
            "days16",
            "days20",
        ],
    ).set_index("j")


def reaction(a, outcome="mean", fewest=4):
    """The five slopes of each site [site, part], each moved towards the mean of its group (service and CHP).

    A slope needs days in that range in at least `fewest` fortnights. Without them the site gets the group mean.
    """
    day, use, kind, T, y = daily(a)
    v, X = (y.mean(1) if outcome == "mean" else y.max(1)), T.mean(1)
    p = len(PARTS)
    B, V = np.full((77, p), np.nan), np.full((77, p), np.nan)
    code = (day.year * 1000 + day.month * 10 + kind).to_numpy()
    edge = [-99, 4, 12, 16, 20, 99]
    for j in range(77):
        ok = use & np.isfinite(v[:, j]) & np.isfinite(X[:, j])
        g, block = pd.factorize(code[ok])[0], np.flatnonzero(ok) // 14
        x, z = within(curve(X[ok, j]), g), within(v[ok, j].astype(float), g)
        n = np.array(
            [
                len(np.unique(block[(X[ok, j] > lo) & (X[ok, j] <= hi)]))
                for lo, hi in zip(edge, edge[1:], strict=False)
            ]
        )
        good = n >= fewest
        x = x[:, good]
        inv = np.linalg.pinv(x.T @ x)
        b = inv @ x.T @ z
        s = np.stack([x[block == k].T @ (z - x @ b)[block == k] for k in np.unique(block)])
        B[j, good] = b
        V[j, good] = np.sqrt(np.diag(inv @ s.T @ s @ inv) * n[good] / (n[good] - 1))
    for g in range(3):
        for c in (0, 1):
            i = (a["service"] == g) & (a["chp"] == c)
            for q in range(p):
                j = np.flatnonzero(i & np.isfinite(B[:, q]))
                if len(j) > 2:
                    m, B[j, q] = shrink_level(B[j, q], V[j, q])
                    B[i & ~np.isfinite(B[:, q]), q] = m
                elif i.any():  # one or two sites: the mean of the clinical group
                    B[i & ~np.isfinite(B[:, q]), q] = np.nanmean(B[a["service"] == g, q])
    assert np.isfinite(B).all()
    return B


def shrink(b, se):
    """Empirical Bayes with a normal distribution of true effects (DerSimonian-Laird)."""
    w = 1 / se**2
    m = (w * b).sum() / w.sum()
    q = (w * (b - m) ** 2).sum()
    tau2 = max(0, (q - (len(b) - 1)) / (w.sum() - (w**2).sum() / w.sum()))
    w = 1 / (se**2 + tau2)
    m = (w * b).sum() / w.sum()
    k = tau2 / (tau2 + se**2)
    return m, 1 / np.sqrt(w.sum()), np.sqrt(tau2), m + k * (b - m)


def shrink_level(b, se):
    """As shrink, but the sites keep their plain mean. Sites with a strong reaction are also less precise, so a
    mean weighted by precision lies too low (10% instead of 14% for the hottest days of summer 2026)."""
    tau2 = shrink(b, se)[2] ** 2
    k = tau2 / (tau2 + se**2)
    m = b.mean()
    out = m + k * (b - m)
    return m, out + m - out.mean()


def moran(v, xy, draws=2000):
    d = np.hypot(
        *(np.deg2rad(xy[:, None] - xy) * 6371 * np.array([1, np.cos(np.deg2rad(52.5))])).transpose(
            2, 0, 1
        )
    )
    w = np.exp(-d / 50) * (d > 0)
    f = lambda x: len(x) * ((w * np.outer(x, x)).sum() / w.sum()) / (x**2).sum()  # noqa: E731
    v = v - v.mean()
    rng = np.random.default_rng(5)
    null = np.array([f(rng.permutation(v)) for _ in range(draws)])
    i = f(v)
    return i, (np.sum(null >= i) + 1) / (draws + 1)


def traits(a):
    out = pd.DataFrame(
        {
            "service": a["service"],
            "chp": a["chp"],
            "area": a["area"],
            "latitude": a["coords"][:, 0],
            "kw": 2 * a["scale"],
        }
    )
    e = None
    for y in ("2025_26", "2024_25", "2023_24"):
        t = (
            pd.read_parquet(ROOT / f"code/data/interim/eric_{y}_site.parquet")
            .drop_duplicates("site_code")
            .set_index("site_code")
            .reindex(a["site"])
        )
        keep = [
            "elec_kwh_per_m2",
            "gas_kwh_per_m2",
            "gas_to_elec",
            "mean_build_year",
            "overheating_occurrences",
            "heat_pumps",
            "capacity_kva",
            "max_demand_kw",
            "backlog_high_risk_gbp",
            "backlog_significant_risk_gbp",
            "gia_m2",
            "led_pct",
            "single_rooms_ensuite",
        ]
        t = t[[k for k in keep if k in t]].apply(pd.to_numeric, errors="coerce")
        e = t if e is None else e.combine_first(t)
    e["backlog_per_m2"] = (
        e.backlog_high_risk_gbp.fillna(0) + e.backlog_significant_risk_gbp.fillna(0)
    ) / e.gia_m2
    return pd.concat([out, e.reset_index(drop=True)], axis=1)


def main():
    a = panel()
    s = slopes(a)
    x = traits(a)
    early, late = slopes(a, 0, a["split"][1] // 48), slopes(a, a["split"][4] // 48)
    for k in ("cold", "mild", "heat"):
        s[k + "_eb"] = np.nan
        for g in range(3):
            for c in (0, 1):
                i = (a["service"] == g) & (a["chp"] == c)
                if i.sum() < 3:
                    s.loc[i, k + "_eb"] = s[k][i]
                    if i.any():
                        print(
                            k,
                            GROUPS[g],
                            "CHP" if c else "no CHP",
                            i.sum(),
                            "sites, raw",
                            s[k][i].round(2).tolist(),
                        )
                    continue
                m, se, tau, eb = shrink(s[k][i].to_numpy(), s[k + "_se"][i].to_numpy())
                s.loc[i, k + "_eb"] = eb
                print(
                    f"{k} {GROUPS[g]} {'CHP' if c else 'no CHP'} n={i.sum()} mean {m:+.2f} [{m - 1.96 * se:+.2f}, {m + 1.96 * se:+.2f}] % per deg C, spread between sites {tau:.2f}, range {eb.min():+.2f} to {eb.max():+.2f}"
                )
        print(
            k,
            "same site in the earlier and the test period: Spearman",
            np.round(spearmanr(early[k], late[k], nan_policy="omit")[0], 2),
        )
        r = spearmanr(s["heat"], s["cold"])[0]
    print("heat with cold", round(r, 2))
    plain = a["chp"] == 0
    for k in ("cold", "heat"):
        v = s[k + "_eb"].to_numpy()
        adj = v - pd.Series(v).groupby(a["service"]).transform("mean").to_numpy()
        print(
            k,
            "Moran's I and p",
            np.round(moran(v[plain], a["coords"][plain]), 3),
            "after the group mean",
            np.round(moran(adj[plain], a["coords"][plain]), 3),
        )
        row = []
        for c in [
            "area",
            "kw",
            "latitude",
            "elec_kwh_per_m2",
            "gas_kwh_per_m2",
            "gas_to_elec",
            "mean_build_year",
            "backlog_per_m2",
            "led_pct",
        ]:
            i = plain & x[c].notna().to_numpy()
            r1 = spearmanr(x[c][i], v[i])
            q = [rankdata(z) for z in (x[c][i], adj[i])]
            row.append(
                f"{c} {r1[0]:+.2f} (p {r1[1]:.3f}, within groups {np.corrcoef(q)[0, 1]:+.2f}, n {i.sum()})"
            )
        print(k, "; ".join(row))
    hot = x.overheating_occurrences > 0
    known = x.overheating_occurrences.notna()
    print(
        "sites that reported overheating",
        int(hot.sum()),
        "of",
        int(known.sum()),
        "median heat reaction",
        s.heat_eb[hot & plain].median().round(2),
        "others",
        s.heat_eb[~hot & known & plain].median().round(2),
    )
    pd.concat([s, x], axis=1).assign(site=a["site"]).to_parquet(PRIVATE / "sites.parquet")
    assert HOME


if __name__ == "__main__":
    main()
