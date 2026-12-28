"""Heat of cities at NHS sites in England: air temperature at 2 km, surface temperature at 1 km, and the risk map with local values.

    python city_heat.py stations     errors of the 2 km model and of ERA5 at weather stations
    python city_heat.py sites        hot days and warm nights at each NHS site (private), and how much warmer dense places are
    python city_heat.py maps         England at 1 km: hot days and warm nights, checked by leaving out blocks of 50 km
    python city_heat.py risk         the risk map with local heat in place of ERA5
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
    rows = []
    for name, v in {"hot days, ERA5": d.hot, "hot days, 2 km": d.hot_city, "warm nights, ERA5": d.night, "warm nights, 2 km": d.night_city, "surface at night": d.surface_night, "surface by day": d.surface_day,
                    "hot days and warm nights, 2 km": rank(d.hot_city) + rank(d.night_city)}.items():  # fmt: skip
        d["heat"] = rank(v)
        for people, col in {"older or ill": "people", "deprived": "poor"}.items():
            d["poor"] = rank(d.imd_5km)
            s, _ = overlap(d, keys=("heat", "building", col))
            rows.append(s.assign(heat=name, people=people))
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


if __name__ == "__main__":
    pd.set_option("display.width", 230, "display.max_rows", 300, "display.max_columns", 40)
    {k: globals()[k] for k in ("stations", "sites", "risk", "maps", "towns") if k in globals()}[
        sys.argv[1]
    ]()
