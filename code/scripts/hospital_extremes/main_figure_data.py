"""Data that the main figure on extreme weather needs in addition to the tables: maps, temperature distributions, one example week.

    python main_figure_data.py [maps] [often] [temperatures] [week]
writes event_maps.npz, often_maps.npz, event_temperatures.csv and example_week.csv (no single site)
"""

import sys

import numpy as np
import pandas as pd
import xarray as xr
from daily_quantiles import days
from events import read
from response import windows
from run_rich import weather
from scenario_base import HOME, RAM, panel

MAPS = {
    "s2026": ([(2026, 6), (2026, 7), (2026, 8)], 0.95),
    "w2010": ([(2010, 12), (2011, 1), (2011, 2)], 0.05),
}
SEASON = {
    "summer": ((6, 7, 8), ["realised", "s2022", "s2026", "s2026@2040s"]),
    "winter": ((12, 1, 2), ["realised", "w2010", "w2010@2040s"]),
}


def maps():
    """Mean temperature of the hottest or coldest 5% of days at each cell of the ERA5 grid."""
    out = {}
    for name, (use, p) in MAPS.items():
        t = xr.concat(
            [read(y, m)[0].drop_vars(["expver", "number"], errors="ignore") for y, m in use],
            "valid_time",
        )
        d = t.resample(valid_time="1D").mean().to_numpy()
        cut = np.quantile(d, p, axis=0)
        k = d >= cut if p > 0.5 else d <= cut
        out[name] = np.where(k, d, 0).sum(0) / k.sum(0)
        lat, lon = t.latitude.to_numpy(), t.longitude.to_numpy()
        print(name, len(d), "days, range", out[name].min().round(1), out[name].max().round(1))
    np.savez(HOME / "event_maps.npz", lat=lat, lon=lon, **out)


def grid_job(job):
    """Share of days hotter (colder) than the hottest (coldest) 5% of days of the 1.5 deg C window, by cell, in the windows of one climate model."""
    from warming_maps import window

    m, years = job
    out = {}
    for name, months, p in (("s2026", (6, 7, 8), 95), ("w2010", (12, 1, 2), 5)):
        x = {
            k: (window(m, y, "tasmax", months) + window(m, y, "tasmin", months)) / 2
            for k, y in years.items()
        }
        cut = np.nanpercentile(x[1.5], p, axis=0)
        out[name] = {
            k: 100 * np.nanmean(v > cut if p > 50 else v < cut, axis=0) for k, v in x.items()
        }
    return out


def often():
    """Map for the 2040s with intermediate emissions (SSP2-4.5): median of the climate models."""
    from concurrent.futures import ProcessPoolExecutor

    from climate import NEX
    from decades import steps

    w = pd.read_csv(RAM / "warming_levels.csv")
    jobs = [
        (m, {float(r.level): int(r.year) for r in g.itertuples() if r.level <= 2})
        for m, g in w.groupby("model")
    ]
    step = float(
        steps()
        .query("scenario == 'SSP2-4.5' and decade == '2040s' and since == 'present'")
        .best.iloc[0]
    )
    with ProcessPoolExecutor(6) as pool:
        got = list(pool.map(grid_job, jobs))
    with np.load(next(NEX.glob("*_tasmax.npz"))) as z:
        lat, lon, land = z["lat"], np.unwrap(z["lon"], period=360) - 360, z["x"][0] != -32768
    out = {}
    for name in ("s2026", "w2010"):
        v = np.stack([g[name][1.5] + step / 0.5 * (g[name][2.0] - g[name][1.5]) for g in got])
        out[name] = np.where(land, np.median(v, 0), np.nan)
        print(
            name,
            "share of days in the 2040s: median cell",
            np.nanmedian(out[name]).round(1),
            "range",
            np.nanmin(out[name]).round(1),
            np.nanmax(out[name]).round(1),
            "models",
            len(got),
        )
    np.savez(HOME / "often_maps.npz", lat=lat, lon=lon, step=step, **out)


def field(name):
    """Temperature of a run, or of a past event in the climate of the 2040s (SSP2-4.5), interpolated between the runs."""
    if "@" not in name:
        return weather(name)["temp"]
    from decades import steps

    event = name.partition("@")[0]
    x = float(
        steps()
        .query("scenario == 'SSP2-4.5' and decade == '2040s' and since == @event")
        .best.iloc[0]
    )
    a, b, c = (weather(event + k)["temp"] for k in ("", "g2", "g4"))
    return a + (b - a) * x / 0.5 if x <= 0.5 else b + (c - b) * (x - 0.5) / 2


def temperatures(a):
    """Density of the temperature of all sites and days, with the part from the hottest or coldest 5% of days of each site."""
    rows, month = [], a["month"][a["anchors"]]
    for season, (months, names) in SEASON.items():
        hot = season == "summer"
        for name in names:
            x = windows(a, field(name))[np.isin(month, months)][:, :, 0]
            cut = np.nanquantile(x, 0.95 if hot else 0.05, axis=0)
            k = np.isfinite(x)
            tail = (x > cut if hot else x < cut)[k]
            v = x[k]
            grid = np.arange(-14, 36.01, 0.25)
            h = 0.6
            K = np.exp(-0.5 * ((grid[:, None] - v[None]) / h) ** 2) / (
                h * np.sqrt(2 * np.pi) * len(v)
            )
            rows.append(
                pd.DataFrame(
                    {
                        "season": season,
                        "name": name,
                        "temperature": grid,
                        "density": K.sum(1),
                        "extreme": K[:, tail].sum(1),
                        "median": np.median(v),
                        "extreme_mean": v[tail].mean(),
                    }
                )
            )
    t = pd.concat(rows)
    t.to_csv(HOME / "event_temperatures.csv", index=False)
    print(
        t.groupby(["season", "name"], sort=False)[["median", "extreme_mean"]]
        .first()
        .round(1)
        .to_string()
    )


def week(a, model="large"):
    """The seven-day forecast for acute hospitals with the hottest scenario weather: mean over the hospitals of each quantile."""
    k = np.asarray(a["service"]) == 0
    folder = RAM / "runs" / f"{model}_rich"
    T1, T0 = (days(a, weather(n)["temp"])[:, k].mean((1, 2)) for n in ("s2026", "issued"))
    have = np.array(
        [
            (folder / "s2026" / f"{b}.npz").exists() and np.isin(a["month"][b], (6, 7, 8))
            for b in a["anchors"]
        ]
    )
    i = int(np.where(have, T1, -99).argmax())
    b, rows = int(a["anchors"][i]), []
    for name in ("issued", "s2026"):
        with np.load(folder / name / f"{b}.npz") as z:
            q = 100 * z["q"][k].astype(float).mean(0)
        W = weather(name)["temp"]
        run = a["runs"][b]
        step = a["slotutc"][b] - 48 * run + np.arange(336)
        lo, w = step // 12, (step % 12) / 12
        temp = (W[run][k][:, lo] * (1 - w) + W[run][k][:, lo + 1] * w).mean(0)
        rows += [
            (name, h / 48, pd.Timestamp(a["wall"][b + h]).hour, *q[h], temp[h]) for h in range(336)
        ]
    t = pd.DataFrame(
        rows, columns=["weather", "day", "hour", "p10", "p50", "p90", "p99", "temperature"]
    )
    t.to_csv(HOME / "example_week.csv", index=False)
    print(
        "issue",
        pd.Timestamp(a["wall"][b]),
        "mean temperature",
        T0[i].round(1),
        "->",
        T1[i].round(1),
    )
    print(
        t.groupby("weather")[["p10", "p50", "p90", "p99", "temperature"]]
        .agg(["mean", "max"])
        .round(1)
        .to_string()
    )


if __name__ == "__main__":
    A = panel()
    for part in sys.argv[1:] or ["maps", "often", "temperatures", "week"]:
        {
            "maps": maps,
            "often": often,
            "temperatures": lambda: temperatures(A),
            "week": lambda: week(A),
        }[part]()
