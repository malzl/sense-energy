"""Which estimator of the temperature effect predicts a summer (winter) that it has not seen?

Rehearsal for summer 2026. One season is hidden. Each estimator learns the effect of weather on daily demand from
the other readings: only earlier ones ("forward") or all others ("left out"). It then receives the realised weather
of the hidden season and predicts the contrast

    demand on the hottest (coldest) 5% of days of a site  minus  demand on its other days
    of the same month and type of day,

in % of the mean demand of the site. The contrast needs no level or trend, so the same number can be registered
now for summer 2026 and compared with the meters later. All estimators see temperature on the day, the mean of the
three days before, and irradiance, unless the name says otherwise.
"""

import sys
import warnings

import numpy as np
import pandas as pd
from response import fit, hinge, within
from scenario_base import ERA5, FOUR, HALF, HOME, RAM, four, panel
from sites import daily, shrink_level, traits

warnings.filterwarnings("ignore")
THREADS = 1
PARTS = RAM / "rehearsal"
SEASON = {"summer": (6, 7, 8), "winter": (12, 1, 2)}


def daily_weather(a):
    """Daily means (local days) of realised weather by site: temperature, irradiance, humidity, wind, rain."""
    store = RAM / "daily_weather.npz"
    if store.exists():
        with np.load(store) as z:
            return {k: z[k] for k in z.files}
    names = ["t2m", "ssrd", "d2m", "u10", "v10", "tp"]
    t = pd.read_parquet(
        ERA5,
        columns=["site_code", "datetime", *names],
        filters=[("site_code", "in", list(a["site"]))],
    )
    first = pd.Timestamp(a["wall"][0], tz="UTC") - pd.Timedelta(days=5)
    hours = pd.date_range(
        first.floor("h"), pd.Timestamp(a["utc"][-1], tz="UTC") + pd.Timedelta(days=1), freq="h"
    )
    out = {}
    offset = (a["wall"] - a["utc"])[::48] // (2 * HALF)  # whole hours between local time and UTC
    n = len(a["wall"]) // 48
    day0 = 24 * 5 + 24 * np.arange(n)[:, None] - offset[:n, None] + np.arange(24)
    grid = {
        k: t.pivot(index="datetime", columns="site_code", values=k)
        .reindex(hours)[list(a["site"])]
        .to_numpy("f")
        for k in names
    }
    grid["wind"] = np.hypot(grid.pop("u10"), grid.pop("v10"))
    for k, v in grid.items():
        out[k] = v[day0.clip(max=len(hours) - 1)].mean(1)
    out["ssrd"] = out["ssrd"] / 3600
    for k in ("t2m", "d2m"):
        out[k] = out[k] - 273.15
    before = [grid["t2m"][(day0 - 24 * k).clip(min=0)].mean(1) - 273.15 for k in (1, 2, 3)]
    out["lag"] = np.nanmean(before, 0)
    np.savez(store, **out)
    return out


def table(a):
    day, use, kind, T, y = daily(a)
    w = daily_weather(a)
    n = len(day)
    e = np.abs(np.nanmean(w["t2m"] - T.mean(1)))
    assert e < 0.1, e
    col = lambda v: np.repeat(np.asarray(v)[:, None], 77, 1)  # noqa: E731
    d = dict(
        y=y.mean(1),
        peak=y.max(1),
        T=w["t2m"],
        L=w["lag"],
        S=w["ssrd"],
        dew=w["d2m"],
        wind=w["wind"],
        rain=w["tp"],
        use=col(use),
        kind=col(kind),
        month=col(day.month),
        year=col(day.year),
        doy=col(day.dayofyear),
        t=col(np.arange(n)),
        site=np.repeat(np.arange(77)[None], n, 0),
    )
    d["cell"] = d["site"] * 10_000_000 + d["year"] * 1000 + d["month"] * 10 + d["kind"]
    d["block"] = d["t"] // 14
    return day, d


def convex(t):
    """Slopes below 12, from 12 to 16, from 16 to 20 and above 20 deg C (the last one added after the first rehearsal)."""
    return np.stack(
        [
            np.minimum(t - 12, 0),
            np.clip(t, 12, 16) - 12,
            np.clip(t, 16, 20) - 16,
            np.maximum(t - 20, 0),
        ],
        -1,
    )


def doses(d, lag=True, sun=True, shape=convex):
    x = [shape(d["T"])]
    if lag:
        h = hinge(d["L"])
        x.append(h[..., [0, 2]])
    if sun:
        warm = np.isin(d["month"], (4, 5, 6, 7, 8, 9))
        x.append(np.stack([d["S"] / 100 * warm, d["S"] / 100 * ~warm], -1))
    return np.concatenate(x, -1)


# Estimators. Each returns the effect of weather for every day and site, up to a constant per site, month and type of day.


def by_group(d, X, train, grp, outcome):
    """Regression within site, month and type of day; one set of slopes per group."""
    out = np.full(d["y"].shape, np.nan)
    for g in range(4):
        j = grp == g
        ok = train & j[None]
        c = pd.factorize(d["cell"][ok])[0]
        b = fit(
            within(X[ok].astype(float), c),
            within(d[outcome][ok].astype(float), c)[:, None],
            d["block"][ok],
            2,
        )[0]
        out[:, j] = (X[:, j] @ b)[..., 0]
    return out


def by_site(d, X, train, grp, outcome):
    """The same regression per site, each slope moved towards the mean of the group (empirical Bayes)."""
    p = X.shape[-1]
    B, V = np.full((77, p), np.nan), np.full((77, p), np.nan)
    for j in range(77):
        ok = train[:, j]
        c = pd.factorize(d["cell"][ok, j])[0]
        x, z = within(X[ok, j].astype(float), c), within(d[outcome][ok, j].astype(float), c)
        if ok.sum() < 200:
            continue
        inv = np.linalg.pinv(x.T @ x)
        b = inv @ x.T @ z
        e = z - x @ b
        s = np.stack(
            [x[k].T @ e[k] for k in [d["block"][ok, j] == m for m in np.unique(d["block"][ok, j])]]
        )
        B[j], V[j] = b, np.sqrt(np.diag(inv @ s.T @ s @ inv))
    for g in range(4):
        for q in range(p):
            i = np.flatnonzero(
                (grp == g) & np.isfinite(B[:, q]) & (V[:, q] > 1e-6) & (V[:, q] < 1e3)
            )
            m, eb = shrink_level(B[i, q], V[i, q])
            B[grp == g, q] = m
            B[i, q] = eb
    return np.einsum("ijk,jk->ij", X, B)


def nuisance(d, ok, extra=()):
    ang = 2 * np.pi * d["doy"][ok] / 365.25
    return np.column_stack(
        [
            d["site"][ok],
            d["kind"][ok],
            np.sin(ang),
            np.cos(ang),
            d["doy"][ok],
            d["t"][ok],
            *[d[k][ok] for k in extra],
        ]
    )


def trees(x, y, cat=(0,), rounds=150, **kw):
    import lightgbm as lgb

    p = dict(
        objective="l2",
        learning_rate=0.1,
        num_leaves=31,
        max_bin=127,
        min_data_in_leaf=60,
        feature_fraction=0.8,
        bagging_fraction=0.8,
        bagging_freq=1,
        num_threads=THREADS,
        verbose=-1,
        seed=1,
        cat_smooth=20,
    )
    return lgb.train(p | kw, lgb.Dataset(x, y, categorical_feature=list(cat)), rounds)


def residuals(d, X, train, outcomes, extra=()):
    """Cross-fitted residuals of demand and doses given site, season, trend and type of day (folds of fortnights)."""
    W = nuisance(d, train, extra)
    Z = np.column_stack([d[k][train] for k in outcomes] + [X[train]]).astype(float)
    fold = np.random.default_rng(4).permutation(200)[d["block"][train]] % 5
    R = np.empty_like(Z)
    for k in range(5):
        i = fold == k
        for q in range(Z.shape[1]):
            R[i, q] = Z[i, q] - trees(W[~i], Z[~i, q]).predict(W[i])
    n = len(outcomes)
    return {o: (R[:, i], R[:, n:]) for i, o in enumerate(outcomes)}


def double_ml(d, X, train, grp, outcome, res):
    """Partially linear double machine learning: slopes per group from the residuals."""
    ry, rx = res
    g = grp[d["site"][train]]
    out = np.full(d["y"].shape, np.nan)
    for k in range(4):
        b = np.linalg.lstsq(rx[g == k], ry[g == k], rcond=None)[0]
        out[:, grp == k] = X[:, grp == k] @ b
    return out


def forest(d, X, train, grp, outcome, res, tr):
    """Causal forest (EconML) on the same residuals. Slopes depend on the traits of the site."""
    from econml.grf import CausalForest

    ry, rx = res
    f = CausalForest(
        n_estimators=200,
        min_samples_leaf=100,
        max_samples=0.25,
        max_depth=None,
        n_jobs=THREADS,
        random_state=3,
        inference=False,
        fit_intercept=True,
    )
    f.fit(tr[d["site"][train]], rx, ry)
    b = f.predict(tr)
    return np.einsum("ijk,jk->ij", X, b)


def swap(d, train, outcome):
    """Ordinary prediction model (LightGBM) with the weather exchanged, without any causal correction."""
    extra = ("T", "L", "S")
    m = trees(nuisance(d, train, extra), d[outcome][train])
    ok = np.isfinite(d["T"])
    out = np.full(d["y"].shape, np.nan)
    out[ok] = m.predict(nuisance(d, ok, extra))
    return out


def contrast(d, v, valid, season, year, hot=None):
    """Extreme days minus other days of the same site, month and type of day. Returns rows [day, site] and values."""
    y = d["year"] + (d["month"] == 12) * (season == "winter")
    inside = valid & np.isin(d["month"], SEASON[season]) & (y == year)
    if hot is None:
        x = np.where(inside, d["T"], np.nan)
        few = inside.sum(0) < 45
        q = np.nanquantile(x, 0.95 if season == "summer" else 0.05, axis=0)
        hot = inside & ((d["T"] > q) if season == "summer" else (d["T"] < q)) & ~few[None]
    else:
        hot = hot & inside
    rest = inside & ~hot
    code = pd.factorize(d["cell"].ravel())[0].reshape(hot.shape)
    n = np.bincount(code[rest], minlength=code.max() + 1)
    i = hot & (n[code] >= 1)
    res = {}
    for k, z in v.items():
        m = np.bincount(code[rest], z[rest], code.max() + 1) / np.maximum(n, 1)
        res[k] = z[i] - m[code[i]]
    return np.argwhere(i), res


def numbers(a, grp):
    x = traits(a)
    keep = [
        "service",
        "chp",
        "area",
        "latitude",
        "kw",
        "elec_kwh_per_m2",
        "gas_to_elec",
        "mean_build_year",
        "led_pct",
    ]
    x = x[keep].astype(float)
    x["area"], x["kw"] = np.log(x["area"]), np.log(x["kw"])
    return x.fillna(x.median()).to_numpy()


def estimates(d, train, grp, tr, outcome, res):
    X = doses(d)
    out = {}
    out["regression, one slope above 16"] = by_group(
        d, doses(d, False, False, hinge), train, grp, outcome
    )
    out["regression, day only"] = by_group(d, doses(d, False, False), train, grp, outcome)
    out["regression"] = by_group(d, X, train, grp, outcome)
    out["regression by site"] = by_site(d, X, train, grp, outcome)
    out["double ML"] = double_ml(d, X, train, grp, outcome, res)
    out["causal forest"] = forest(d, X, train, grp, outcome, res, tr)
    out["LightGBM, weather exchanged"] = swap(d, train, outcome)
    return out


CASES = [
    (s, y, h)
    for s, years in (("summer", (2023, 2024, 2025)), ("winter", (2024, 2025, 2026)))
    for y in years
    for h in ("forward", "left out")
]
CASES.remove(("summer", 2023, "forward"))  # no earlier summer
CASES.remove(("winter", 2024, "forward"))  # the first winter begins with the readings


def case(k):
    season, year, scheme = CASES[k]
    a = panel()
    grp = four(a)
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
    y = d["year"] + (d["month"] == 12) * (season == "winter")
    hidden = np.isin(d["month"], SEASON[season]) & (y == year)
    train = valid & (d["t"] < d["t"][hidden].min() if scheme == "forward" else ~hidden)
    res = residuals(d, doses(d), train, ("y", "peak"))
    edge = np.where(train, d["T"], np.nan)
    edge = np.nanmax(edge, 0) if season == "summer" else np.nanmin(edge, 0)
    rows, single = [], []
    for outcome in ("y", "peak"):
        f = estimates(d, train, grp, tr, outcome, res[outcome])
        at, c = contrast(d, dict(measured=d[outcome]) | f, valid, season, year)
        g, b = grp[at[:, 1]], at[:, 0] // 7
        warm = d["T"][at[:, 0], at[:, 1]]
        new = warm > edge[at[:, 1]] if season == "summer" else warm < edge[at[:, 1]]
        for m in f:
            s = pd.DataFrame(dict(j=at[:, 1], m=c["measured"], p=c[m])).groupby("j").mean()
            single.append(
                (
                    outcome,
                    season,
                    year,
                    scheme,
                    m,
                    len(s),
                    np.abs(s.m - s.p).mean(),
                    np.corrcoef(s.m, s.p)[0, 1],
                )
            )
        for q in range(5):
            i = (g == q) if q < 4 else (g != 1)
            ids, inv = np.unique(b[i], return_inverse=True)
            w = np.random.default_rng(2).multinomial(len(ids), np.ones(len(ids)) / len(ids), 2000)
            n = np.bincount(inv)
            for m in f:
                e = (w @ np.bincount(inv, (c["measured"] - c[m])[i])) / (w @ n)
                rows.append(
                    (
                        outcome,
                        season,
                        year,
                        scheme,
                        (FOUR + ["All without acute CHP"])[q],
                        m,
                        c["measured"][i].mean(),
                        c[m][i].mean(),
                        *np.percentile(e, [2.5, 97.5]),
                        i.sum(),
                        len(ids),
                        warm[i].mean(),
                        new[i].mean(),
                    )
                )
    PARTS.mkdir(exist_ok=True, mode=0o700)
    pd.DataFrame(
        rows,
        columns=[
            "outcome",
            "season",
            "year",
            "scheme",
            "group",
            "estimator",
            "measured",
            "predicted",
            "error_lo",
            "error_hi",
            "site_days",
            "weeks",
            "temperature",
            "new_share",
        ],
    ).to_csv(PARTS / f"{k}_groups.csv", index=False)
    pd.DataFrame(
        single,
        columns=[
            "outcome",
            "season",
            "year",
            "scheme",
            "estimator",
            "sites",
            "mean_abs_error",
            "correlation",
        ],
    ).to_csv(PARTS / f"{k}_sites.csv", index=False)
    print(CASES[k], "done", flush=True)


def collect():
    t, s = (
        pd.concat([pd.read_csv(PARTS / f"{k}_{x}.csv") for k in range(len(CASES))])
        for x in ("groups", "sites")
    )
    t.to_csv(HOME / "rehearsal.csv", index=False)
    s.to_csv(HOME / "rehearsal_sites.csv", index=False)
    pd.set_option("display.width", 250)
    for o in ("y", "peak"):
        for h in ("forward", "left out"):
            u = t[t.outcome.eq(o) & t.scheme.eq(h)]
            p = u.pivot_table(
                index=["season", "year", "group"],
                columns="estimator",
                values="predicted",
                sort=False,
            )
            p.insert(
                0, "measured", u.groupby(["season", "year", "group"], sort=False).measured.first()
            )
            print(o, h)
            print(p.round(1).to_string())
    for v in ("mean_abs_error", "correlation"):
        print(v)
        print(
            s.pivot_table(
                index=["outcome", "season", "scheme"], columns="estimator", values=v, sort=False
            )
            .round(2)
            .to_string()
        )


if __name__ == "__main__":
    # python counterfactual.py K (one case, several can run at the same time); python counterfactual.py (tables)
    case(int(sys.argv[1])) if len(sys.argv) > 1 else collect()
