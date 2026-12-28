"""Tests of the hypotheses in hypotheses.py: deprivation around a hospital and how its estate performs.

    python tests.py confirm    nine confirmatory tests, with second year, within-trust comparison and sensitivity
    python tests.py explore    other neighbourhood indicators, false discovery rate 10 %

Effect: per standard deviation of the exposure across sites. Log outcomes and backlog: % difference; yes/no: odds ratio
and points of probability; reactions: points of daily demand per deg C; hot days: days per summer.
Intervals: delete-one-trust jackknife, t distribution. Within trust: trust fixed effects (demeaned for linear models,
conditional on trusts with both answers for logit through trust dummies, trust dummies for Poisson).
"""

import sys

import numpy as np
import pandas as pd
from base import HOME, OUT, PRIVATE, YEARS, controls, era5_days, jumps, sites
from hypotheses import CONFIRMATORY, EXPLORATORY, EXPOSURE, SENSITIVITY
from scipy.special import expit
from scipy.stats import t as student

MIN_SITES = 10


def solve(X, y, kind, beta=None):
    if kind == "ols":
        return np.linalg.lstsq(X, y, rcond=None)[0]
    if beta is None:
        beta = np.zeros(X.shape[1])
        beta[0] = np.log(y.mean() / (1 - y.mean())) if kind == "logit" else np.log(y.mean())
    ridge = 1e-6 * len(y) * np.eye(X.shape[1])
    for _ in range(60):
        eta = np.clip(X @ beta, -30, 30)
        mu = expit(eta) if kind == "logit" else np.exp(eta)
        w = np.maximum(mu * (1 - mu) if kind == "logit" else mu, 1e-9)
        step = np.linalg.solve((X * w[:, None]).T @ X + ridge, X.T @ (y - mu))
        beta = beta + step * min(1, 4 / np.abs(step).max())
        if np.abs(step).max() < 1e-7:
            break
    return beta


def jackknife(X, y, trust, kind, extra=None):
    """Coefficient of the first column after the intercept (column 1), its s.e. and p value."""
    full = solve(X, y, kind)
    stat = lambda b, o: np.r_[b[1], extra(b, X[o], y[o]) if extra else []]  # noqa: E731
    u = np.unique(trust)
    everyone = np.ones(len(y), bool)
    b0 = stat(full, everyone)
    drop = []
    for g in u:
        o = trust != g
        keep = X[o].std(0) > 0
        keep[0] = True
        b = np.zeros(X.shape[1])
        b[keep] = solve(X[o][:, keep], y[o], kind, full[keep] if kind != "ols" else None)
        drop.append(stat(b, o))
    drop, G = np.array(drop), len(u)
    se = np.sqrt((G - 1) / G * ((drop - drop.mean(0)) ** 2).sum(0))
    q = student.ppf(0.975, G - 1)
    return dict(
        b=b0[0],
        se=se[0],
        lo=b0[0] - q * se[0],
        hi=b0[0] + q * se[0],
        p=2 * student.sf(abs(b0[0] / se[0]), G - 1),
        trusts=G,
        more=b0[1:],
        more_se=se[1:],
        q=q,
    )


def points(b, X, y):
    """Mean change of the probability when the exposure rises by one standard deviation."""
    Z = X.copy()
    Z[:, 1] += 1
    return [100 * (expit(Z @ b) - expit(X @ b)).mean()]


def shown(r, kind, log=True):
    if kind == "ols" and not log:
        return dict(effect=r["b"], lo95=r["lo"], hi95=r["hi"], unit="units")
    if kind == "logit":
        out = dict(
            effect=np.exp(r["b"]), lo95=np.exp(r["lo"]), hi95=np.exp(r["hi"]), unit="odds ratio"
        )
        if len(r["more"]):
            out |= dict(
                points=r["more"][0],
                points_lo95=r["more"][0] - r["q"] * r["more_se"][0],
                points_hi95=r["more"][0] + r["q"] * r["more_se"][0],
            )
        return out
    return dict(
        effect=100 * np.expm1(r["b"]),
        lo95=100 * np.expm1(r["lo"]),
        hi95=100 * np.expm1(r["hi"]),
        unit="%",
    )


def joined(year):
    n = pd.read_parquet(PRIVATE / "places_neighbourhood.parquet").set_index("site_code")
    d = sites(year)
    return d.join(n.drop(columns=[c for c in n if c in d]), on="site_code")


def national(d, outcome, kind, exposure, regions=True, density=False, within=False, only=None):
    s = d[d[outcome].notna() & d[exposure].notna()].reset_index(drop=True)
    if only:
        s = s[s.type.eq("acute") == (only == "acute")].reset_index(drop=True)
    if within:  # trusts with at least two sites, for yes/no and Poisson with both a positive and (yes/no) a zero answer
        g = s.groupby("trust_code")[outcome]
        ok = g.transform("size") > 1
        if kind != "ols":
            ok &= g.transform("sum") > 0
        if kind == "logit":
            ok &= g.transform("mean") < 1
        s = s[ok].reset_index(drop=True)
    x = ((s[exposure] - d[exposure].mean()) / d[exposure].std()).to_numpy()
    C = controls(s, outcome, regions=regions and not within)
    if density:
        C = np.c_[C, s.density_5km]
    y = s[outcome].to_numpy(float)
    trust = pd.factorize(s.trust_code)[0]
    if within:
        T = np.eye(trust.max() + 1)[trust]
        if kind == "ols":
            m = lambda v: v - T @ ((T.T @ v) / T.sum(0)[(...,) + (None,) * (v.ndim - 1)])  # noqa: E731
            X = m(np.c_[x, C[:, 1:]])
            X = np.c_[np.zeros(len(y)), X[:, X.std(0) > 1e-9]]
            y = m(y)
        else:
            X = np.c_[np.ones(len(y)), x, C[:, 1:], T[:, 1:]]
    else:
        X = np.c_[np.ones(len(y)), x, C[:, 1:]]
    r = jackknife(X, y, trust, kind, points if kind == "logit" and not within else None)
    return dict(
        sites=len(s), trusts=r["trusts"], p=r["p"], **shown(r, kind), detectable=detectable(r, kind)
    )


def detectable(r, kind, log=True):
    """Smallest effect found with 80 % probability (single test at 5 %), on the scale of the table."""
    b = r["se"] * (r["q"] + student.ppf(0.8, r["trusts"] - 1))
    return b if kind == "ols" and not log else np.exp(b) if kind == "logit" else 100 * np.expm1(b)


def metered():
    """H7 and H8: reaction of demand at the 77 metered sites, all days and the two halves of the period."""
    s = pd.read_parquet(HOME / "private/sites.parquet")
    n = pd.read_parquet(PRIVATE / "places_neighbourhood.parquet").set_index("site_code")
    roster = pd.read_csv(HOME.parents[2] / "hospital_forecast_v2/roster.csv").sort_values("j")
    assert (roster.site.to_numpy() == s.site.to_numpy()).all()
    miss = ~s.site.isin(n.index)
    print("metered sites without a row in the return:", int(miss.sum()))
    return s, n.reindex(s.site), roster.trust.to_numpy()


def slopes(first=0, last=None):
    import os

    from base import ROOT

    sys.path.insert(0, str(ROOT / "code/scripts/hospital_extremes"))
    here = os.getcwd()
    from grid import load
    from sites import slopes as f

    os.chdir(here)
    return f(load("main"), first, last)


def confirm():
    data, rows = {y: joined(y) for y in YEARS}, []
    for h, (outcome, kind) in CONFIRMATORY.items():
        for year in YEARS:
            for label, o in dict(
                primary={},
                within=dict(within=True),
                density=dict(density=True),
                no_regions=dict(regions=False),
                **{e: dict(exposure=e) for e in SENSITIVITY},
                imd_krig=dict(exposure="imd_krig"),
                imd_krig5km=dict(exposure="imd_krig5km"),
                steady={},
                steady_within=dict(within=True),
                acute=dict(only="acute"),
                not_acute=dict(only="not_acute"),
            ).items():
                o, d = dict(o), data[year]
                e = o.pop("exposure", EXPOSURE)
                if label.startswith("steady"):
                    if outcome != "heat":
                        continue
                    d = data[year][~data[year].trust_code.isin(jumps(outcome)[0])]
                if e not in d:
                    continue
                rows.append(
                    dict(
                        test=h,
                        outcome=outcome,
                        year=year,
                        version=label,
                        **national(d, outcome, kind, e, **o),
                    )
                )
            print(h, year, flush=True)
    s, n, trust = metered()
    import datetime as dt

    from grid import load

    a = load("main")
    day = pd.DatetimeIndex(a["wall"][::48])
    cut = int(day.get_loc(pd.Timestamp(dt.date(2025, 2, 1))))
    sets = {
        "all": (s, "primary"),
        "first": (slopes(0, cut), "before February 2025"),
        "second": (slopes(cut, None), "from February 2025"),
    }
    base = np.c_[(s.service == 0), (s.service == 1), s.chp > 0].astype(float)
    x = n[EXPOSURE].to_numpy()
    for h, k in (("H7", "heat"), ("H8", "cold")):
        for v, label in sets.values():
            y, se = v[k].to_numpy(float), v[k + "_se"].to_numpy(float)
            ok = np.isfinite(y) & np.isfinite(se) & np.isfinite(x) & (se > 0)
            # weights: known error of each slope plus the spread between sites (method of moments)
            X = np.c_[np.ones(ok.sum()), (x[ok] - x[ok].mean()) / x[ok].std(), base[ok]]
            e = y[ok] - X @ np.linalg.lstsq(X, y[ok], rcond=None)[0]
            tau2 = max(e.var() - (se[ok] ** 2).mean(), 0.1 * np.median(se[ok]) ** 2)
            w = 1 / np.sqrt(tau2 + se[ok] ** 2)
            r = jackknife_weighted(X, y[ok], w, trust[ok])
            rows.append(
                dict(
                    test=h,
                    outcome=k + " reaction",
                    year="meters",
                    version=label,
                    sites=int(ok.sum()),
                    trusts=r["trusts"],
                    p=r["p"],
                    **shown(r, "ols", False),
                    detectable=detectable(r, "ols", False),
                )
            )
    d = data["2024_25"]
    hot = []
    for y in (2023, 2024, 2025):
        t = era5_days(d.latitude, d.longitude, f"{y}-06-01", f"{y}-08-31", "t_max")[1]
        hot.append((t > 25).sum(0))
    d["hot"] = np.mean(hot, 0)
    for label, reg, e in (
        ("primary", True, EXPOSURE),
        ("no_regions", False, EXPOSURE),
        *((k, True, k) for k in SENSITIVITY),
    ):
        x1 = (d[e] - d[e].mean()) / d[e].std()
        X = (
            np.c_[np.ones(len(d)), x1, pd.get_dummies(d.nhs).to_numpy(float)[:, 1:]]
            if reg
            else np.c_[np.ones(len(d)), x1]
        )
        r = jackknife(X, d.hot.to_numpy(float), pd.factorize(d.trust_code)[0], "ols")
        rows.append(
            dict(
                test="H9",
                outcome="hot days",
                year="2023-2025",
                version=label,
                sites=len(d),
                trusts=r["trusts"],
                p=r["p"],
                **shown(r, "ols", False),
                detectable=detectable(r, "ols", False),
            )
        )
    o = pd.DataFrame(rows)
    main = o[o.version.eq("primary") & o.year.ne("2025_26")].copy()
    order = main.p.sort_values().index
    m = len(order)
    holm = np.minimum(1, np.maximum.accumulate(main.p[order].to_numpy() * (m - np.arange(m))))
    o.loc[order, "p_holm"] = holm
    o.to_csv(OUT / "deprivation_tests.csv", index=False, float_format="%.5g")
    print(
        o[o.version.isin(["primary", "within", "before February 2025", "from February 2025"])]
        .round(4)
        .to_string()
    )


def jackknife_weighted(X, y, w, trust):
    return jackknife(X * w[:, None], y * w, trust, "ols")


def explore():
    data, rows = {y: joined(y) for y in YEARS}, []
    for e in EXPLORATORY:
        for outcome, kind in CONFIRMATORY.values():
            for year in YEARS:
                for label in ("primary", "within"):
                    r = national(data[year], outcome, kind, f"{e}_5km", within=label == "within")
                    rows.append(dict(exposure=e, outcome=outcome, year=year, version=label, **r))
        print(e, flush=True)
    o = pd.DataFrame(rows)
    main = o[o.version.eq("primary") & o.year.eq("2024_25")]
    order = main.p.sort_values()
    q = (order * len(order) / np.arange(1, len(order) + 1))[::-1].cummin()[::-1]
    o.loc[q.index, "q_bh"] = q
    o.to_csv(OUT / "neighbourhood_explore.csv", index=False, float_format="%.5g")
    keep = o.loc[q.index[q < 0.1], ["exposure", "outcome"]].drop_duplicates()
    print("below 10 % false discovery rate:", len(keep))
    print(o.merge(keep).round(4).to_string())


if __name__ == "__main__":
    {"confirm": confirm, "explore": explore}[sys.argv[1]]()
