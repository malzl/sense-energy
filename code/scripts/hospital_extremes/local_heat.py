"""Does the local temperature or the condition of the building change how demand reacts to heat and cold? Meter readings, 77 sites.

    python local_heat.py measures     share of the variation of demand explained by ERA5 and by the 2 km model, and by daily mean, maximum, minimum
    python local_heat.py buildings    rise of demand per deg C for sites with more and less severe backlog, and with older and newer buildings

All comparisons hold the site, the month of the record and the kind of day fixed. Five folds of whole fortnights; intervals resample fortnights
(measures) or fortnights and trusts (buildings).
"""

import sys

import numpy as np
import pandas as pd
from readings_only import groups, load
from response import within
from scenario_base import HOME, ROOT, four
from temperature_paths import city

INTERIM = ROOT / "code/data/interim"
FINE = {
    "all year": range(1, 13),
    "June to August": (6, 7, 8),
    "November to March": (11, 12, 1, 2, 3),
}


def local(a, day, T):
    """The 2 km temperature on the days and half-hours of the readings."""
    u, first = city(a)
    start = (pd.DatetimeIndex(day)[0].tz_localize(None) - pd.Timestamp("2022-04-01")).days * 24
    n = T.shape[0] * 24
    v = u[start : start + n].reshape(T.shape[0], 24, 77)
    return np.repeat(v, 2, 1)


def bend(v, levels):
    k = np.nanquantile(v, levels)
    return [v] + [np.maximum(v - x, 0) for x in k]


def measures():
    a, day, use, kind, T, y, _, code = load()
    U, G = local(a, day, T), groups(a)
    print(
        "correlation of the two sources, daily mean",
        np.corrcoef(T.mean(1).ravel(), U.mean(1).ravel())[0, 1].round(4),
    )
    last = lambda v: np.concatenate([np.full((1, 77), np.nan), v[:-1]])  # noqa: E731
    Q = [0.1, 0.3, 0.5, 0.7, 0.9, 0.97]
    spec = {}
    for name, x in (("ERA5", T), ("2 km", U)):
        m, hi, lo = x.mean(1), x.max(1), x.min(1)
        four_h = x.reshape(len(x), 6, 8, 77).mean(2)
        spec |= {f"{name}, daily mean": bend(m, Q), f"{name}, daily maximum": bend(hi, Q), f"{name}, daily minimum": bend(lo, Q), f"{name}, mean, maximum and minimum": bend(m, Q) + bend(hi, Q) + bend(lo, Q),
                 f"{name}, six parts of the day": sum((bend(four_h[:, i], Q[1::2]) for i in range(6)), []), f"{name}, daily mean and day before": bend(m, Q) + bend(last(m), Q)}  # fmt: skip
    rng, rows, mon = np.random.default_rng(1), [], day.month.to_numpy()
    every = [t for s in spec.values() for t in s]
    for season, months in FINE.items():
        d = np.flatnonzero(use & np.isin(mon, list(months)))
        for g in ("Acute, without CHP", "Other inpatient", "Other clinical"):
            s = np.flatnonzero(G[g][0])
            at = np.ix_(d, s)
            cell0, blk0 = (
                (s[None] * 10**7 + code[d][:, None]).ravel(),
                np.repeat(d[:, None] // 14, len(s), 1).ravel(),
            )
            X0 = np.stack([t[at].ravel() for t in every], -1).astype(float)
            for what, v in (("daily mean", y.mean(1)), ("daily peak", y.max(1))):
                z0 = v[at].ravel().astype(float)
                ok = np.isfinite(z0) & np.isfinite(X0).all(1)
                cell, blk = pd.factorize(cell0[ok])[0], blk0[ok]
                z, X = within(z0[ok], cell), within(X0[ok], cell)
                ids = np.unique(blk)
                one = (blk[:, None] == ids).astype(float)
                X = X.astype("f4")
                part = [np.flatnonzero(blk == i) for i in ids]
                A = np.stack([X[i].T @ X[i] for i in part]).astype(float)
                C = np.stack([X[i].T @ z[i] for i in part])
                base, k, err = one.T @ z**2, 0, {}
                for name, t in spec.items():
                    j = np.arange(k, k + len(t))
                    k += len(t)
                    e = np.empty(len(ids))
                    for f in range(5):
                        te = ids % 5 == f
                        M = A[~te].sum(0)[np.ix_(j, j)]
                        b = np.linalg.solve(M + 1e-4 * np.diag(np.diag(M) + 1e-9), C[~te].sum(0)[j])
                        r = (z - X[:, j] @ b) ** 2
                        e[te] = (one.T @ r)[te]
                    err[name] = e
                w = np.r_[
                    np.ones((1, len(ids))),
                    rng.multinomial(len(ids), np.ones(len(ids)) / len(ids), 1000),
                ]
                r2 = {n: 100 * (1 - (w @ e) / (w @ base)) for n, e in err.items()}
                for n, v2 in r2.items():
                    q = v2 - r2["ERA5, daily mean"]
                    rows.append(
                        (season, g, what, n, v2[0], q[0], *np.percentile(q[1:], [2.5, 97.5]))
                    )
    t = pd.DataFrame(
        rows, columns=["season", "group", "demand", "temperature", "explained", "gain", "lo", "hi"]
    )
    t.to_csv(HOME / "temperature_measures.csv", index=False)
    t["v"] = [
        f"{e:.1f} ({g:+.1f} [{lo:+.1f},{hi:+.1f}])"
        for e, g, lo, hi in zip(t.explained, t.gain, t.lo, t.hi, strict=True)
    ]
    print(
        t.pivot(index="temperature", columns=["season", "group", "demand"], values="v")
        .T.reset_index()[["season", "group", "demand", *spec]]
        .to_string()
    )


def buildings():
    a, day, use, kind, T, y, _, code = load()
    e = (
        pd.read_parquet(INTERIM / "eric_2025_26_site.parquet")
        .drop_duplicates("site_code")
        .set_index("site_code")
    )
    old = (
        pd.read_parquet(INTERIM / "eric_2024_25_site.parquet")
        .drop_duplicates("site_code")
        .set_index("site_code")
    )
    ids = [str(s) for s in a["site"]]
    get = lambda f: f(e).reindex(ids).fillna(f(old).reindex(ids)).to_numpy(float)  # noqa: E731
    severe = get(lambda d: (d.backlog_high_risk_gbp + d.backlog_significant_risk_gbp) / d.gia_m2)
    built = get(lambda d: d.mean_build_year)
    G, trust = four(a), pd.factorize(a["trust"])[0]
    print(
        "sites with values",
        np.isfinite(severe).sum(),
        np.isfinite(built).sum(),
        "without severe backlog",
        (severe == 0).sum(),
    )
    m = T.mean(1)
    mon, rows = day.month.to_numpy(), []
    rng = np.random.default_rng(2)
    for side, months, x in (
        ("heat", (6, 7, 8), np.maximum(m - 17, 0)),
        ("cold", (11, 12, 1, 2, 3), np.maximum(8 - m, 0)),
    ):
        d = np.flatnonzero(use & np.isin(mon, months))
        for what, v in (("daily mean", y.mean(1)), ("daily peak", y.max(1))):
            ab, cb = [], []
            for s in range(77):
                z, q = v[d, s].astype(float), x[d, s]
                ok = np.isfinite(z) & np.isfinite(q)
                c = pd.factorize(code[d][ok])[0]
                z1, q1 = within(z[ok], c), within(q[ok], c)
                b = d[ok] // 14
                ab.append(np.bincount(b, q1 * q1, 100))
                cb.append(np.bincount(b, q1 * z1, 100))
            ab, cb = np.array(ab), np.array(cb)
            slope = cb.sum(1) / ab.sum(1)
            fort, tr = (
                rng.exponential(size=(1000, 100)),
                rng.exponential(size=(1000, trust.max() + 1))[:, trust],
            )
            draw = (fort @ cb.T) / np.maximum(fort @ ab.T, 1e-9)
            for trait, t in (("severe backlog per m2", severe), ("older buildings", -built)):
                for name, inside in (
                    ("all sites, within the clinical group", G >= 0),
                    ("without acute CHP", G != 1),
                    ("other inpatient", G == 2),
                    ("other clinical", G == 3),
                ):
                    ok = inside & np.isfinite(t) & np.isfinite(slope)
                    r = np.full(77, np.nan)
                    for g in np.unique(G[ok]):
                        k = ok & (g == G)
                        r[k] = pd.Series(t[k]).rank(pct=True) - (k.sum() + 1) / (2 * k.sum())
                    hi, lo = ok & (r > 0), ok & (r <= 0)

                    def gap(b, w):
                        tot = 0
                        n = 0
                        for g in np.unique(G[ok]):  # noqa: B023
                            h, l_ = hi & (g == G), lo & (g == G)  # noqa: B023
                            if h.any() and l_.any():
                                k = h.sum() + l_.sum()
                                tot = tot + k * (
                                    (b[..., h] * w[..., h]).sum(-1) / w[..., h].sum(-1)
                                    - (b[..., l_] * w[..., l_]).sum(-1) / w[..., l_].sum(-1)
                                )
                                n += k
                        return tot / n

                    g1 = gap(draw, tr)
                    rows.append(
                        (
                            side,
                            what,
                            trait,
                            name,
                            int(ok.sum()),
                            slope[lo].mean(),
                            slope[hi].mean(),
                            gap(slope, np.ones(77)),
                            *np.percentile(g1, [2.5, 97.5]),
                        )
                    )
    t = pd.DataFrame(
        rows,
        columns=[
            "side",
            "demand",
            "trait",
            "sites",
            "n",
            "lower_half",
            "upper_half",
            "gap",
            "lo",
            "hi",
        ],
    )
    t.to_csv(HOME / "building_response.csv", index=False)
    print(t.round(2).to_string())


if __name__ == "__main__":
    pd.set_option("display.width", 260, "display.max_columns", 40, "display.max_colwidth", 40)
    {"measures": measures, "buildings": buildings}[sys.argv[1]]()
