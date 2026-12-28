"""Is there a spatial pattern beyond what the sites are? Variograms, kriging and controlled CRPS.

    python kriging.py estates   electricity per floor area, 1,736 NHS sites (ERIC 2024/25)
    python kriging.py visits    visit traits at NHS areas (level per m2, weekend share, December rise, travel)
    python kriging.py crps      CRPS from meter history alone at 77 sites: place before and after controls

Ordinary kriging with an exponential variogram (nugget, partial sill, range) fitted to pairs of
different trusts by weighted least squares. Skill: share of variance explained at sites of a trust
that is left out, 100 (1 - MSE kriging / MSE mean); negative means that kriging is worse than the mean.
"""

import sys

import numpy as np
import pandas as pd
from national import design, table
from scipy.optimize import least_squares
from visit_areas import ROOT, areas, source

EXPLORE = ROOT / "results/experiments/clinical_review/profiles/figure_agent/current/explore"
BINS = np.r_[0, 5, 10, 20, 30, 45, 60, 80, 110, 150, 200, 260, 330]


def gamma(h, p):
    return p[0] + p[1] * (1 - np.exp(-3 * h / p[2]))


def variogram(xy, z, group):
    h = np.hypot(*(xy[:, None] - xy[None]).transpose(2, 0, 1)) / 1e3
    i, j = np.triu_indices(len(z), 1)
    ok = group[i] != group[j]
    d, g = h[i, j][ok], 0.5 * (z[i] - z[j])[ok] ** 2
    b = np.digitize(d, BINS) - 1
    rows = [
        (d[b == k].mean(), g[b == k].mean(), (b == k).sum())
        for k in range(len(BINS) - 1)
        if (b == k).sum() >= 20
    ]
    r = np.array(rows)
    s = z.var()
    fit = least_squares(
        lambda p: np.sqrt(r[:, 2]) * (gamma(r[:, 0], p) - r[:, 1]) / s,
        [0.7 * s, 0.3 * s, 60],
        bounds=([0, 0, 5], [3 * s, 3 * s, 400]),
    )
    return r, fit.x


def krige(xy, z, to, p):
    n = len(z)
    h = np.hypot(*(xy[:, None] - xy[None]).transpose(2, 0, 1)) / 1e3
    A = np.ones((n + 1, n + 1))
    A[:n, :n] = p[1] * np.exp(-3 * h / p[2]) + np.eye(n) * (p[0] + 1e-9)
    A[n, n] = 0
    k = np.hypot(*(to[:, None] - xy[None]).transpose(2, 0, 1)) / 1e3
    B = np.c_[p[1] * np.exp(-3 * k / p[2]), np.ones(len(to))]
    w = np.linalg.solve(A, B.T)
    return w[:n].T @ z, p[0] + p[1] - (w * B.T).sum(0)


def skill(xy, z, group, folds=20):
    """Leave whole trusts out, refit the variogram each time."""
    u = np.unique(group)
    f = np.random.default_rng(20261222).permutation(len(u)) % min(folds, len(u))
    where = f[np.searchsorted(u, group)]
    pred, mean = np.empty(len(z)), np.empty(len(z))
    for k in np.unique(where):
        a, b = where != k, where == k
        pred[b] = krige(xy[a], z[a], xy[b], variogram(xy[a], z[a], group[a])[1])[0]
        mean[b] = z[a].mean()
    return 100 * (1 - ((z - pred) ** 2).mean() / ((z - mean) ** 2).mean())


def shuffled(xy, z, group, n=99):
    """Near-pair semivariance (under 30 km) relative to the variance, against permutations over sites."""
    h = np.hypot(*(xy[:, None] - xy[None]).transpose(2, 0, 1)) / 1e3
    i, j = np.triu_indices(len(z), 1)
    ok = (group[i] != group[j]) & (h[i, j] < 30)
    i, j = i[ok], j[ok]
    rng = np.random.default_rng(1)
    stat = lambda v: 0.5 * ((v[i] - v[j]) ** 2).mean() / v.var()  # noqa: E731
    base = stat(z)
    return base, (1 + sum(stat(rng.permutation(z)) <= base for _ in range(n))) / (n + 1)


def report(name, xy, z, group, rows, curves):
    r, p = variogram(xy, z, group)
    near, pv = shuffled(xy, z, group)
    rows.append(
        dict(
            series=name,
            sites=len(z),
            trusts=len(np.unique(group)),
            sd=z.std(),
            nugget_share=100 * p[0] / (p[0] + p[1]),
            range_km=p[2],
            near_semivariance_ratio=near,
            permutation_p=pv,
            kriging_skill_pct=skill(xy, z, group),
        )
    )
    curves += [
        dict(series=name, km=a, semivariance=b, pairs=int(c), variance=z.var(), fitted=gamma(a, p))
        for a, b, c in r
    ]
    return p


def estates():
    import geopandas as gp

    d = table("2024_25", "2024-04-01").reset_index(drop=True)
    g = gp.GeoSeries(gp.points_from_xy(d.longitude, d.latitude), crs=4326).to_crs(27700)
    xy, trust = np.c_[g.x, g.y], d.trust_code.to_numpy(str)
    y = d.ly.to_numpy()
    X = np.c_[design(d, ["type", "size", "age", "chp"])]
    z = y - X @ np.linalg.lstsq(X, y, rcond=None)[0]
    london = d.nhs.eq("LONDON").to_numpy(float)
    X2 = np.c_[X, london]
    z2 = y - X2 @ np.linalg.lstsq(X2, y, rcond=None)[0]
    rows, curves = [], []
    for name, v in (
        ("electricity per m2, as reported", y - y.mean()),
        ("after site type, size, age and CHP", z),
        ("also after London", z2),
    ):
        p = report(name, xy, v, trust, rows, curves)
        if name.startswith("after"):
            e, n = np.meshgrid(np.arange(130e3, 660e3, 10e3), np.arange(5e3, 660e3, 10e3))
            m, s2 = krige(xy, v, np.c_[e.ravel(), n.ravel()], p)
            pd.DataFrame(
                dict(
                    x=e.ravel(),
                    y=n.ravel(),
                    pct=100 * np.expm1(m),
                    sd=np.sqrt(np.maximum(s2 - p[0], 0)),
                )
            ).to_csv(EXPLORE / "data/kriged_electricity.csv", index=False, float_format="%.5g")
    save(rows, "kriging_estates")
    pd.DataFrame(curves).to_csv(
        EXPLORE / "data/variogram_estates.csv", index=False, float_format="%.5g"
    )


def heating():
    """Heating fuel per m2 (ERIC 2024/25) after type and size, then also after heating degree days."""
    import geopandas as gp
    from estate_efficiency import controls, year
    from visit_areas import INTERIM

    d = year(sys.argv[2] if len(sys.argv) > 2 else "2024_25")
    d = d[d.latitude.notna() & d.heat.between(20, 1500)].reset_index(drop=True)
    g = gp.GeoSeries(gp.points_from_xy(d.longitude, d.latitude), crs=4326).to_crs(27700)
    xy, trust = np.c_[g.x, g.y], d.trust_code.to_numpy(str)
    with np.load(INTERIM / "era5_grid_days.npz") as f:
        day = pd.DatetimeIndex(f["date"])
        first = int(d.year.iloc[0][:4])
        t = f["t_mean"][np.asarray((day >= f"{first}-04-01") & (day < f"{first + 1}-04-01"))]
        hdd = np.maximum(15.5 - t, 0).sum(0)[
            np.abs(f["lat"][:, None] - d.latitude.to_numpy()).argmin(0),
            np.abs(f["lon"][:, None] - d.longitude.to_numpy()).argmin(0),
        ]
    y = np.log(d.heat.to_numpy())
    X = controls(d)
    rows, curves = [], []
    for name, Z in (
        ("heating fuel per m2, same type and size", X),
        ("also same heating degree days", np.c_[X, np.log(hdd)]),
    ):
        report(name, xy, y - Z @ np.linalg.lstsq(Z, y, rcond=None)[0], trust, rows, curves)
    save(rows, f"kriging_heating_{d.year.iloc[0]}")
    pd.DataFrame(curves).to_csv(
        EXPLORE / f"data/variogram_heating_{d.year.iloc[0]}.csv", index=False, float_format="%.5g"
    )


def visits():
    a = areas()
    c = source()[0][a.index]
    a = a[a.days.eq(366) & a.median_visits.ge(50)]
    c = c[a.index]
    d = c.index
    normal = (d.month < 12) & (d.dayofweek < 5)
    week = c[normal].mean()
    far = a["tra_n20000"] + a["tra_n50000"] + a["tra_n100000"] + a["tra_ntourist"]
    traits = {
        "visits per hectare (log)": np.log(week / a.hectares),
        "weekend visits (% of weekday)": 100 * c[(d.month < 12) & (d.dayofweek >= 5)].mean() / week,
        "summer visits (% of year)": 100
        * c[d.month.isin([6, 7, 8]) & (d.dayofweek < 5)].mean()
        / week,
        "visitors from over 10 km (%)": far,
    }
    xy, trust = (
        a[["x", "y"]].to_numpy(),
        a.trust_code.fillna(pd.Series(a.index.astype(str), a.index)).to_numpy(str),
    )
    rows, curves = [], []
    for name, v in traits.items():
        v = v.to_numpy(float)
        ok = np.isfinite(v) & (np.abs(v - np.nanmedian(v)) < 6 * np.nanstd(v))
        report(name, xy[ok], v[ok] - v[ok].mean(), trust[ok], rows, curves)
    save(rows, "kriging_visits")
    pd.DataFrame(curves).to_csv(
        EXPLORE / "data/variogram_visits.csv", index=False, float_format="%.5g"
    )


def crps():
    import geopandas as gp
    from grid import load

    a = load("main")
    r = pd.read_csv(ROOT / "results/experiments/hospital_forecast_v2/roster.csv").sort_values("j")
    with np.load(EXPLORE.parent / "fig4_peaks/private/large.npz") as f:
        t = f["total"].sum(0).sum(1)
    y = np.log(100 * t[..., 1] / t[..., 0]).ravel()
    lat, lon = np.asarray(a["coords"])[:77].T
    g = gp.GeoSeries(gp.points_from_xy(lon, lat), crs=4326).to_crs(27700)
    xy, trust = np.c_[g.x, g.y], r.trust.to_numpy(str)
    service = np.asarray(a["service"])[:77]
    with np.load(ROOT / "results/experiments/hospital_forecast_v2/panel.npz") as f:
        q = f["y"].reshape(-1, 48, 77).astype(float)
        day = pd.DatetimeIndex(f["day"][::48])
        weekday, hol = f["weekday"][::48], f["holiday"][::48].astype(bool)
    use = (day >= "2023-06-01") & (day < "2025-01-31") & (np.asarray(weekday) < 5) & ~hol
    tot = pd.DataFrame(q[use].sum(1))
    level = np.log(tot.mean().to_numpy())
    month = tot.groupby(day[use].to_period("M")).transform("mean")
    var = np.log(
        ((tot - month).std() / tot.mean()).to_numpy()
    )  # day-to-day variation around the month
    chp = r.chp.astype(str).to_numpy()
    base = np.c_[np.ones(77), service == 0, service == 1]
    sets = {
        "as observed": np.ones((77, 1)),
        "same services": base,
        "and same size and CHP": np.c_[base, level, chp == pd.Series(chp).mode()[0]],
        "and same day-to-day variation": np.c_[base, level, chp == pd.Series(chp).mode()[0], var],
    }
    print("CHP values", pd.Series(chp).value_counts().to_dict())
    region = r.region.astype(str).str.upper()
    band = pd.qcut(lat, 3, labels=["s", "m", "n"]).astype(str)
    london = region.str.contains("LONDON").to_numpy()
    code, u = pd.factorize(r.trust)
    W = np.r_[
        [np.ones(77)], np.random.default_rng(20261222).exponential(size=(3999, len(u)))[:, code]
    ]
    rows, sp, curves = [], [], []
    for label, C in sets.items():
        for name, one, use in (
            ("southern third against northern third", band == "s", band != "m"),
            ("London against all other sites", london, np.ones(77, bool)),
            ("London against northern third", london, london | (band == "n")),
        ):
            X = np.c_[one.astype(float), C][use]
            keep = np.r_[True, X[:, 1:].std(0) > 0]
            keep[1] = True
            X = X[:, keep]
            A = np.einsum("bi,ij,ik->bjk", W[:, use], X, X) + 1e-9 * np.eye(X.shape[1])
            b = 100 * np.expm1(
                np.linalg.solve(A, (W[:, use] @ (X * y[use, None]))[..., None])[:, 0, 0]
            )
            rows.append(
                dict(
                    comparison=name,
                    controls=label,
                    sites=int(one[use].sum()),
                    others=int((~one[use]).sum()),
                    trusts=len(set(trust[use & one])),
                    pct=b[0],
                    lo95=np.percentile(b[1:], 2.5),
                    hi95=np.percentile(b[1:], 97.5),
                )
            )
        z = y - C @ np.linalg.lstsq(C, y, rcond=None)[0]
        report(label, xy, z, trust, sp, curves)
    save(rows, "crps_place")
    save(sp, "kriging_crps")
    X = sets["and same day-to-day variation"]
    full = (
        1
        - ((y - X @ np.linalg.lstsq(X, y, rcond=None)[0]) ** 2).sum() / ((y - y.mean()) ** 2).sum()
    )
    one = np.c_[np.ones(77), var]
    print(
        "R2 of log CRPS: all controls",
        round(full, 2),
        " day-to-day variation alone",
        round(
            1
            - ((y - one @ np.linalg.lstsq(one, y, rcond=None)[0]) ** 2).sum()
            / ((y - y.mean()) ** 2).sum(),
            2,
        ),
    )


def save(rows, name):
    out = pd.DataFrame(rows)
    out.to_csv(EXPLORE / f"data/{name}.csv", index=False, float_format="%.5g")
    print(name, out.round(2).to_string(), sep="\n")


if __name__ == "__main__":
    globals()[sys.argv[1]]()
