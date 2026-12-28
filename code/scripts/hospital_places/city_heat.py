# ruff: noqa: B023 (the functions are called inside the same turn of the loop)
"""Heat of cities at NHS sites in England: air temperature at 2 km, surface temperature at 1 km, and the risk map with local values.

    python city_heat.py stations     errors of the 2 km model and of ERA5 at weather stations
    python city_heat.py sites        hot days and warm nights at each NHS site (private), and how much warmer dense places are
    python city_heat.py maps         England at 1 km: hot days and warm nights, checked by leaving out blocks of 50 km
    python city_heat.py risk         the risk map with local heat in place of ERA5
    python city_heat.py people       people whose nearest acute hospital is hot, old and in bad condition
    python city_heat.py towns        night heat of the largest towns against the country around them

Hot day: maximum above 25 deg C. Warm night: minimum above 15 deg C (days in UTC, June to August).
"""

import sys

import numpy as np
import pandas as pd
from base import INTERIM, PRIVATE, era5_days
from pyproj import Transformer
from urban_heat_fetch import OUT as FILES
from urban_heat_fetch import STEP, cell

HOME = PRIVATE.parent / "places"
YEARS = (2023, 2024, 2025)  # as in the first risk map
MODIS = "+proj=sinu +lon_0=0 +x_0=0 +y_0=0 +R=6371007.181 +units=m +no_defs"
HOT, WARM = 25, 15


def air(years=YEARS):
    """Daily maximum and minimum [day, cell], days, and the cells."""
    hi, lo, when = [], [], []
    for y in years:
        files = sorted(f for f in (FILES / "air").glob(f"{y}_*.npz"))
        z = [np.load(f) for f in files]
        t = np.concatenate([k["t"] for k in z]).reshape(-1, 92, 24)
        hi.append(t.max(-1).T)
        lo.append(t.min(-1).T)
        when.append(pd.date_range(f"{y}-06-01", f"{y}-08-31"))
    c = pd.DataFrame(
        dict(i=np.concatenate([k["i"] for k in z]), j=np.concatenate([k["j"] for k in z]))
    )
    c["lat"], c["lon"] = c.i * STEP[0], c.j * STEP[1]
    return np.concatenate(hi), np.concatenate(lo), when[0].append(when[1:]), c


def at_cells(c, lat, lon):
    look = pd.Series(np.arange(len(c)), index=pd.MultiIndex.from_frame(c[["i", "j"]]))
    return look.loc[list(zip(*cell(lat, lon), strict=True))].to_numpy()


def surface(name, first=2018, last=2026):
    """Mean summer surface temperature [row, column] of both satellites and all years, with the affine of the grid."""
    rows = []
    for h in ("17", "18"):
        total = n = 0
        for y in range(first, last + 1):
            with np.load(FILES / "surface" / f"{y}_h{h}v03.npz") as z:
                for sat in ("MOD", "MYD"):
                    v, k = z[f"{name}_{sat}"], z[f"n_{name}_{sat}"]
                    total, n = total + np.where(k > 0, v * k, 0), n + k
                if h == "17" and y == first:
                    step = z["transform"]
        rows.append(np.where(n >= 20, total / np.maximum(n, 1), np.nan))
    return np.concatenate(rows, 1), step


def sample(v, step, lat, lon, reach=1):
    """Mean of the (2 reach + 1)^2 cells around each point."""
    x, y = Transformer.from_crs(4326, MODIS, always_xy=True).transform(
        np.asarray(lon), np.asarray(lat)
    )
    col, row = (
        ((np.asarray(x) - step[2]) / step[0]).astype(int),
        ((np.asarray(y) - step[5]) / step[4]).astype(int),
    )
    k = np.arange(-reach, reach + 1)
    r, c = (
        np.clip(row[:, None, None] + k[:, None], 0, v.shape[0] - 1),
        np.clip(col[:, None, None] + k, 0, v.shape[1] - 1),
    )
    return np.nanmean(v[r, c], (1, 2))


def boot(d, stat, groups, draws=1999):
    """Interval from draws of whole groups."""
    code, ids = pd.factorize(groups)
    w = np.random.default_rng(20261228).exponential(size=(draws + 1, len(ids)))
    w[0] = 1
    r = stat(w[:, code])
    return r[0], *np.percentile(r[1:], [2.5, 97.5])


def stations():
    hi, lo, when, c = air()
    s = pd.read_parquet(FILES / "stations.parquet")
    d = pd.read_parquet(INTERIM / "isd_hourly.parquet", columns=["station_id", "datetime", "t_c"])
    d = d[d.station_id.isin(s.station_id)]
    t = pd.DatetimeIndex(d.datetime)
    t = t.tz_localize(None) if t.tz is not None else t
    d = d.assign(day=t.normalize())
    d = d[d.day.isin(when)]
    g = d.groupby(["station_id", "day"]).t_c.agg(["max", "min", "count"])
    g = g[g["count"] >= 20]
    s = s[s.station_id.isin(g.index.get_level_values(0))].reset_index(drop=True)
    ref = {
        k: g[k].unstack(0).reindex(index=when, columns=s.station_id).to_numpy()
        for k in ("max", "min")
    }
    at = at_cells(c, s.latitude, s.longitude)
    e = {
        k: np.concatenate(
            [era5_days(s.latitude, s.longitude, f"{y}-06-01", f"{y}-08-31", n)[1] for y in YEARS]
        )
        for k, n in (("max", "t_max"), ("min", "t_min"))
    }
    rows = []
    for k, u, limit in (("max", hi[:, at], HOT), ("min", lo[:, at], WARM)):
        for name, m in (("2 km model", u), ("ERA5", e[k])):
            ok = np.isfinite(ref[k])
            x = np.where(ok, m - ref[k], np.nan)
            days, true = (
                np.nansum(np.where(ok, m > limit, np.nan), 0) / 3,
                np.nansum(np.where(ok, ref[k] > limit, np.nan), 0) / 3,
            )
            rows.append(
                (
                    k,
                    name,
                    ok.sum(),
                    np.nanmean(x),
                    np.sqrt(np.nanmean(x**2)),
                    np.nanstd(np.nanmean(x, 0)),
                    true.mean(),
                    days.mean(),
                    np.corrcoef(days, true)[0, 1],
                )
            )
    out = pd.DataFrame(
        rows,
        columns=[
            "value",
            "source",
            "days",
            "bias",
            "rmse",
            "spread_between_stations",
            "station_days",
            "model_days",
            "correlation",
        ],
    )
    out.to_csv(HOME / "city_stations.csv", index=False)
    print(len(s), "stations\n", out.round(2).to_string())


def table():
    """NHS sites with ERA5, 2 km and surface values; the frame of the risk map."""
    from risk_map import load

    d = load()
    hi, lo, _, c = air()
    at = at_cells(c, d.latitude, d.longitude)
    d["hot_city"], d["night_city"] = (hi[:, at] > HOT).sum(0) / 3, (lo[:, at] > WARM).sum(0) / 3
    d["tmax"], d["tmin"] = hi[:, at].mean(0), lo[:, at].mean(0)
    for k, n in (("tmax", "t_max"), ("tmin", "t_min")):
        d[k + "_era5"] = np.concatenate(
            [era5_days(d.latitude, d.longitude, f"{y}-06-01", f"{y}-08-31", n)[1] for y in YEARS]
        ).mean(0)
    for k in ("Day", "Night"):
        v, step = surface(k)
        d["surface_" + k.lower()] = sample(v, step, d.latitude, d.longitude)
    return d


def sites():
    d = table()
    d.to_parquet(PRIVATE / "city_heat_sites.parquet")
    f = d.density_5km.rank(pct=True)
    d["place"] = np.select(
        [f > 0.8, f > 0.5, f > 0.2], ["densest fifth", "dense", "less dense"], "least dense fifth"
    )
    d["area"] = d.commissioning_region.str.title().str.replace(" Commissioning Region", "")
    keep = [
        "hot",
        "hot_city",
        "night",
        "night_city",
        "tmax",
        "tmax_era5",
        "tmin",
        "tmin_era5",
        "surface_day",
        "surface_night",
    ]
    a = pd.concat(
        [
            d.groupby(k)[keep].mean().assign(sites=d.groupby(k).size(), by=k)
            for k in ("place", "area", "kind")
        ]
    )
    a.to_csv(HOME / "city_groups.csv")
    print(a.round(2).to_string())
    print(d[keep + ["density_5km", "imd_5km"]].corr("spearman").round(2).to_string())


def risk():
    from risk_map import draws, overlap, rank

    d = pd.read_parquet(PRIVATE / "city_heat_sites.parquet")
    share = lambda v: v.groupby(d.kind).rank(pct=True)  # noqa: E731
    d["building_raw"] = share(d.severe / d.area) + share(-d.mean_build_year)
    rows = []
    for name, v in {"hot days, ERA5": d.hot, "hot days, 2 km": d.hot_city, "warm nights, ERA5": d.night, "warm nights, 2 km": d.night_city, "surface at night": d.surface_night, "surface by day": d.surface_day,
                    "hot days and warm nights, 2 km": rank(d.hot_city) + rank(d.night_city)}.items():  # fmt: skip
        d["heat"] = rank(v)
        for people, col in {"older or ill": "people", "deprived": "poor"}.items():
            d["poor"] = rank(d.imd_5km)
            s, _ = overlap(d, keys=("heat", "building", col))
            rows.append(s.assign(heat=name, people=people))
        d["alike"] = rank(
            d.groupby("kind").building_raw.rank(pct=True)
        )  # old and in bad condition for its kind of site
        s, _ = overlap(d, keys=("heat", "alike", "people"))
        rows.append(s.assign(heat=name, people="older or ill, building within its kind"))
        W = draws(d.trust_code)
        for q, lab in (
            (d.imd_5km >= d.imd_5km.quantile(0.8), "most deprived fifth"),
            (d.imd_5km <= d.imd_5km.quantile(0.2), "least deprived fifth"),
        ):
            x = (d.heat > 200 / 3).to_numpy(float)
            r = 100 * (W @ (x * q)) / (W @ q.to_numpy(float))
            rows.append(
                pd.DataFrame(
                    [
                        dict(
                            overlap="high heat",
                            sites=int(q.sum()),
                            high=int((x * q).sum()),
                            share=r[0],
                            lo=np.percentile(r[1:], 2.5),
                            hi=np.percentile(r[1:], 97.5),
                            chance=100 / 3,
                            heat=name,
                            people=lab,
                        )
                    ]
                )
            )
    out = pd.concat(rows)
    out.to_csv(HOME / "city_risk.csv", index=False)
    print(out[out.overlap != "none"].round(1).to_string(index=False))


def people():
    """People whose nearest acute hospital is hot, old and in bad condition, with ERA5 and with local heat."""
    import risk_map

    d = pd.read_parquet(PRIVATE / "city_heat_sites.parquet")
    d["building"] = risk_map.rank(
        (risk_map.rank(d.severe / d.area) + risk_map.rank(-d.mean_build_year)) / 2
    )
    out = []
    for name, col in {
        "hot days, ERA5": "hot",
        "hot days, 2 km": "hot_city",
        "warm nights, ERA5": "night",
        "warm nights, 2 km": "night_city",
    }.items():
        r = risk_map.people(d.assign(hot=d[col]))
        out.append((r[0] if isinstance(r, tuple) else r).assign(heat=name))
    t = pd.concat(out)
    t.to_csv(HOME / "city_people.csv", index=False)
    print(t[t.risk.isin(["both", "heat"])].round(1).to_string(index=False))


TOWNS = {
    "London": (51.51, -0.12), "Birmingham": (52.48, -1.90), "Manchester": (53.48, -2.24), "Leeds": (53.80, -1.55), "Liverpool": (53.41, -2.98), "Sheffield": (53.38, -1.47),
    "Newcastle": (54.97, -1.61), "Nottingham": (52.95, -1.15), "Bristol": (51.45, -2.59), "Leicester": (52.63, -1.13),
}  # fmt: skip


def km(lat, lon):
    x, y = Transformer.from_crs(4326, 27700, always_xy=True).transform(
        np.asarray(lon), np.asarray(lat)
    )
    return np.stack([x, y], -1) / 1000


def hourly_cells(years=YEARS):
    t = []
    for y in years:
        z = [np.load(f) for f in sorted((FILES / "air").glob(f"{y}_*.npz"))]
        t.append(np.concatenate([k["t"] for k in z]))
    return np.concatenate(t, 1)  # [cell, hour]


def towns():
    """How much warmer dense places are than the country within 40 km: by hour, on usual and hot days, and by distance from the centre of ten cities."""
    from scipy.spatial import cKDTree

    hi, lo, when, c = air()
    n = pd.read_parquet(PRIVATE / "city_heat_sites.parquet")
    at = at_cells(c, n.latitude, n.longitude)
    c["density"] = (
        pd.Series(n.density_5km.to_numpy()).groupby(at).mean().reindex(range(len(c))).to_numpy()
    )
    c["imd"] = pd.Series(n.imd_5km.to_numpy()).groupby(at).mean().reindex(range(len(c))).to_numpy()
    p = km(c.lat, c.lon)
    rural = np.flatnonzero(c.density <= c.density.quantile(0.3))
    near = cKDTree(p[rural]).query(p, k=12)
    w = np.where(near[0] <= 40, 1 / (near[0] + 5), 0)
    ok = (w > 0).sum(1) >= 4
    w = w / np.maximum(w.sum(1, keepdims=True), 1e-9)
    ref = rural[near[1]]
    dense = np.flatnonzero(ok & (c.density >= c.density.quantile(0.8)))
    t = hourly_cells()
    hot = np.repeat(hi.mean(1) >= np.quantile(hi.mean(1), 0.9), 24)
    block = np.repeat(np.arange(len(when)) // 7, 24)
    d = t[dense] - np.einsum("cr,crh->ch", w[dense], t[ref[dense]])
    rows = []
    for name, k in (("all days", np.ones(len(hot), bool)), ("hottest tenth of days", hot)):
        for h in range(24):
            q = k & (np.arange(len(hot)) % 24 == h)
            v = pd.DataFrame(dict(v=d[:, q].mean(0), b=block[q]))
            rows.append(
                (
                    name,
                    h,
                    *boot(v, lambda W: (W @ v.v) / W.sum(1), v.b),
                    *np.percentile(d[:, q].mean(1), [10, 90]),
                )
            )
    pd.DataFrame(rows, columns=["days", "hour", "warmer", "lo", "hi", "p10", "p90"]).to_csv(
        HOME / "city_hours.csv", index=False
    )
    print(
        pd.DataFrame(rows, columns=["days", "hour", "warmer", "lo", "hi", "p10", "p90"])
        .query("hour in (3, 5, 9, 14, 21, 23)")
        .round(2)
        .to_string()
    )
    # Extra heat of each place against the country around it, and deprivation within the same part of England.
    extra = dict(
        night=lo.mean(0) - (w * lo.mean(0)[ref]).sum(1),
        day=hi.mean(0) - (w * hi.mean(0)[ref]).sum(1),
        warm=((lo > WARM).sum(0) - (w * (lo > WARM).sum(0)[ref]).sum(1)) / 3,
        hot=((hi > HOT).sum(0) - (w * (hi > HOT).sum(0)[ref]).sum(1)) / 3,
    )
    for k, v in extra.items():
        c["extra_" + k] = np.where(ok, v, np.nan)
        n["extra_" + k] = c["extra_" + k].to_numpy()[at]
    n["fifth"] = pd.qcut(n.imd_5km, 5, labels=False)
    out = []
    for k in extra:
        m = n[n["extra_" + k].notna()]
        for f in range(5):
            x, q = m["extra_" + k].to_numpy(), (m.fifth == f).to_numpy(float)
            out.append(
                (k, f + 1, int(q.sum()), *boot(m, lambda W: (W @ (x * q)) / (W @ q), m.trust_code))
            )
        a, b = (m.fifth == 4).to_numpy(float), (m.fifth == 0).to_numpy(float)
        out.append(
            (
                k,
                "most minus least",
                len(m),
                *boot(m, lambda W: (W @ (x * a)) / (W @ a) - (W @ (x * b)) / (W @ b), m.trust_code),
            )
        )
    e = pd.DataFrame(out, columns=["extra", "fifth", "sites", "value", "lo", "hi"])
    e.to_csv(HOME / "city_deprivation.csv", index=False)
    print(e.round(2).to_string())
    n.to_parquet(PRIVATE / "city_heat_sites.parquet")
    rows = []
    night, step = surface("Night")
    day, _ = surface("Day")
    for name, (la, lo_) in TOWNS.items():
        r = np.hypot(*(p - km([la], [lo_])).T)
        out_ = (r > 25) & (r <= 45) & (c.density <= c.density.quantile(0.4)).to_numpy()
        for a, b in ((0, 3), (3, 6), (6, 10), (10, 15), (15, 25), (25, 45)):
            k = (r >= a) & (r < b)
            rows.append(
                (
                    name,
                    (a + b) / 2,
                    k.sum(),
                    lo.mean(0)[k].mean() - lo.mean(0)[out_].mean() if k.any() else np.nan,
                    hi.mean(0)[k].mean() - hi.mean(0)[out_].mean() if k.any() else np.nan,
                    (lo > WARM).sum(0)[k].mean() / 3 if k.any() else np.nan,
                )
            )
    g = pd.DataFrame(rows, columns=["town", "km", "cells", "night", "day", "warm_nights"])
    # surface: rings of the 1 km grid
    yy, xx = np.mgrid[: night.shape[0], : night.shape[1]]
    lon, lat = Transformer.from_crs(MODIS, 4326, always_xy=True).transform(
        step[2] + (xx + 0.5) * step[0], step[5] + (yy + 0.5) * step[4]
    )
    for k, v in (("surface_night", night), ("surface_day", day)):
        val = []
        for la, lo_ in TOWNS.values():
            r = np.hypot((lat - la) * 111.2, (lon - lo_) * 111.2 * np.cos(np.radians(la)))
            base = np.nanmean(v[(r > 25) & (r <= 45)])
            val += [
                np.nanmean(v[(r >= a) & (r < b)]) - base
                for a, b in ((0, 3), (3, 6), (6, 10), (10, 15), (15, 25), (25, 45))
            ]
        g[k] = val
    g.to_csv(HOME / "city_towns.csv", index=False)
    print(g[g.km < 5].round(2).to_string())


def grid():
    """Cells of 1 km (British National Grid) in England, with their position."""
    import geopandas as gpd

    e = gpd.read_file(FILES.parents[1] / "geo/countries_uk.geojson").to_crs(27700)
    name = next(k for k in e.columns if e[k].astype(str).eq("England").any())
    shape = e[e[name] == "England"].union_all()
    x, y = np.arange(80.5, 657), np.arange(5.5, 658)
    X, Y = np.meshgrid(x, y)
    import shapely

    inside = shapely.contains_xy(shape, X * 1000, Y * 1000)
    lon, lat = Transformer.from_crs(27700, 4326, always_xy=True).transform(X * 1000, Y * 1000)
    return x, y, inside, lat, lon


def smooth_era5(lat, lon, name):
    """ERA5 between its cells (linear), mean of the summers."""
    from scipy.interpolate import RegularGridInterpolator

    with np.load(INTERIM / "era5_grid_days.npz") as f:
        day = pd.DatetimeIndex(f["date"])
        v = f[name][np.isin(day.year, YEARS) & np.isin(day.month, (6, 7, 8))]
        la, lo = f["lat"], f["lon"]
    v = v.mean(0) if name != "count" else v
    return RegularGridInterpolator((la[::-1], lo), v[::-1], bounds_error=False, fill_value=None)(
        np.stack([lat, lon], -1)
    )


def maps():
    """Air temperature of the 2 km model at 1,596 cells -> 1 km grid, with ERA5 and the surface temperature as covariates."""
    from sklearn.gaussian_process import GaussianProcessRegressor
    from sklearn.gaussian_process.kernels import Matern, WhiteKernel

    hi, lo, _, c = air()
    out = {
        "tmin": lo.mean(0),
        "tmax": hi.mean(0),
        "warm": np.sqrt((lo > WARM).sum(0) / 3),
        "hot": np.sqrt((hi > HOT).sum(0) / 3),
    }
    s = {k: surface(k) for k in ("Day", "Night")}
    x, y, inside, lat, lon = grid()
    p, q = (
        km(c.lat, c.lon),
        np.stack(
            [
                np.broadcast_to(x, inside.shape)[inside],
                np.broadcast_to(y[:, None], inside.shape)[inside],
            ],
            -1,
        ),
    )

    def design(la, lo_):
        cols = [smooth_era5(la, lo_, "t_min"), smooth_era5(la, lo_, "t_max")] + [
            sample(v, step, la, lo_, r) for (v, step) in s.values() for r in (1, 4)
        ]
        return np.stack(cols, -1)

    A, B = design(c.lat.to_numpy(), c.lon.to_numpy()), design(lat[inside], lon[inside])
    good = np.isfinite(A).all(1)
    fill = np.nanmean(A, 0)
    A, B = np.where(np.isfinite(A), A, fill), np.where(np.isfinite(B), B, fill)
    mu, sd = A.mean(0), A.std(0)
    A, B = np.c_[np.ones(len(A)), (A - mu) / sd], np.c_[np.ones(len(B)), (B - mu) / sd]
    block = pd.factorize(
        pd.Series((p[:, 0] // 50).astype(int) * 1000 + (p[:, 1] // 50).astype(int))
    )[0]
    fold = np.random.default_rng(3).permutation(block.max() + 1)[block] % 8
    rows, keep = [], {}
    kernel = 0.3 * Matern(20, (5, 200), nu=1.5) + WhiteKernel(0.05, (1e-4, 1))
    for name, v in out.items():
        hyper = GaussianProcessRegressor(kernel, n_restarts_optimizer=0, random_state=0)
        sub = np.random.default_rng(5).permutation(len(v))[:500]
        ridge = np.diag([0] + [1.0] * (A.shape[1] - 1))
        beta = np.linalg.solve(A.T @ A + ridge, A.T @ v)
        hyper.fit(p[sub], (v - A @ beta)[sub])

        def predict(tr, F, pos):
            b = np.linalg.solve(A[tr].T @ A[tr] + ridge, A[tr].T @ v[tr])
            g = GaussianProcessRegressor(hyper.kernel_, optimizer=None).fit(
                p[tr], v[tr] - A[tr] @ b
            )
            return F @ b + np.concatenate(
                [g.predict(z) for z in np.array_split(pos, max(1, len(pos) // 20000))]
            )

        hold, plain = np.empty(len(v)), np.empty(len(v))
        for f in range(8):
            te = fold == f
            hold[te] = predict(np.flatnonzero(~te), A[te], p[te])
            E = A[:, :3]
            plain[te] = E[te] @ np.linalg.lstsq(E[~te], v[~te], rcond=None)[0]
        power = 2 if name in ("warm", "hot") else 1
        o, h, e = v**power, np.maximum(hold, 0) ** power, np.maximum(plain, 0) ** power
        r2 = lambda z: 1 - ((o - z) ** 2).sum() / ((o - o.mean()) ** 2).sum()  # noqa: E731
        rows.append(
            (
                name,
                len(v),
                good.sum(),
                r2(h),
                np.sqrt(((o - h) ** 2).mean()),
                r2(e),
                np.sqrt(((o - e) ** 2).mean()),
            )
        )
        m = np.full(inside.shape, np.nan, "f4")
        m[inside] = (
            np.maximum(predict(np.arange(len(v)), B, q), 0) ** power
            if power == 2
            else predict(np.arange(len(v)), B, q)
        )
        keep[name] = m
    for name, k, limit in (("warm_era5", "t_min", WARM), ("hot_era5", "t_max", HOT)):
        d = [
            era5_days(lat[inside], lon[inside], f"{yr}-06-01", f"{yr}-08-31", k)[1] > limit
            for yr in YEARS
        ]
        m = np.full(inside.shape, np.nan, "f4")
        m[inside] = sum(z.sum(0) for z in d) / 3
        keep[name] = m
    for k in ("Day", "Night"):
        m = np.full(inside.shape, np.nan, "f4")
        m[inside] = sample(*s[k], lat[inside], lon[inside], 0)
        keep["surface_" + k.lower()] = m
    np.savez(HOME / "city_maps.npz", x=x, y=y, **keep)
    r = pd.DataFrame(
        rows, columns=["value", "cells", "complete", "r2", "rmse", "r2_era5_only", "rmse_era5_only"]
    )
    r.to_csv(HOME / "city_maps_check.csv", index=False)
    print(r.round(3).to_string())


if __name__ == "__main__":
    pd.set_option("display.width", 230, "display.max_rows", 300, "display.max_columns", 40)
    {
        k: globals()[k]
        for k in ("stations", "sites", "risk", "maps", "towns", "people")
        if k in globals()
    }[sys.argv[1]]()
