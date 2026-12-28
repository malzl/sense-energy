"""Weather forecasts of the test period in a climate that is 2, 3 and 4 deg C warmer than before industry.

NEX-GDDP-CMIP6 gives daily maximum and minimum temperature and irradiance. For each climate model, a 20-year
window around the year in which the model reaches a warming level is compared with its window at 1.5 deg C, which
stands for the present climate. The change of the daily maximum and minimum is taken at 21 quantiles of each
month, at the grid cell of each site, so hot days can warm more than usual days. The median over the models gives
the central scenario. Each forecast then receives the change that belongs to its month and its place in the
distribution of that month. Changes of the maximum and minimum are passed to 0, 6, 12 and 18 UTC with weights
that ERA5 shows for the site and month. Irradiance is multiplied by the ratio of the monthly means.
"""

import sys

import numpy as np
import pandas as pd
from response import windows
from scenario_base import HOME, PRIVATE, RAM, panel
from weather_inputs import issued, months, variant

NEX = RAM / "nex"
Q = np.linspace(0.025, 0.975, 20)
LEVELS = [1.5, 2, 3, 4]


def load_window(model, year, field, ij):
    """Daily values at the sites for the window. Months are taken from the day of the year of the model."""
    out, mon = [], []
    for y in range(year - 9, year + 11):
        f = NEX / f"{model}_{y}_{field}.npz"
        with np.load(f) as z:
            x = z["x"][:, ij[0], ij[1]].astype("f")
        x[x == -32768] = np.nan
        x /= 100 if field != "rsds" else 10
        n = len(x)
        edges = (
            np.cumsum([30] * 11)
            if n == 360
            else np.cumsum([31, 28 + (n == 366), 31, 30, 31, 30, 31, 31, 30, 31, 30])
        )
        out.append(x)
        mon.append(1 + np.searchsorted(edges, np.arange(n), side="right"))
    return np.concatenate(out), np.concatenate(mon)


def cells(a):
    """Nearest cell with land data, by site."""
    f = next(NEX.glob("*_tasmax.npz"))
    with np.load(f) as z:
        lat, lon, land = z["lat"], np.unwrap(z["lon"], period=360), z["x"][0] != -32768
    la, lo = a["coords"].T
    lo = lo + 360  # the box runs from 353.9 to 362 degrees east
    d = np.hypot(lat[:, None, None] - la, (lon[None, :, None] - lo) * np.cos(np.deg2rad(52.5)))
    d[~land] = np.inf
    k = d.reshape(-1, 77).argmin(0)
    print(
        "distance to the cell centre up to",
        round(float(d.reshape(-1, 77).min(0).max() * 111)),
        "km",
    )
    return np.unravel_index(k, land.shape)


def changes(a):
    """Change against the 1.5 deg C window: [model, level, field, month, quantile, site]."""
    w = pd.read_csv(RAM / "warming_levels.csv")
    ij = cells(a)
    models = [
        m
        for m in w.model.unique()
        if all(len(list(NEX.glob(f"{m}_*_{f}.npz"))) for f in ("tasmax", "tasmin", "rsds"))
    ]
    out = np.full((len(models), 4, 3, 12, len(Q), 77), np.nan, "f")
    for i, m in enumerate(models):
        for level, year in w[w.model.eq(m)][["level", "year"]].to_numpy():
            for k, field in enumerate(("tasmax", "tasmin", "rsds")):
                try:
                    x, mon = load_window(m, int(year), field, ij)
                except FileNotFoundError:
                    print("incomplete", m, level, field)
                    continue
                for s in range(1, 13):
                    v = x[mon == s]
                    out[i, LEVELS.index(level), k, s - 1] = (
                        np.nanquantile(v, Q, axis=0) if k < 2 else np.nanmean(v, 0)
                    )
        print(m, flush=True)
    ref = out[:, :1]
    d = out - ref
    d[:, :, 2] = out[:, :, 2] / ref[:, :, 2]
    return models, d


def weights(a, R):
    """Share of the daily range at 0, 6, 12 and 18 UTC, by month and site: T = min + w (max - min)."""
    from scenario_base import era5

    t, _, start = era5(a)
    n = len(t) // 24
    d = t[: n * 24].reshape(n, 24, 77)
    lo, hi = d.min(1), d.max(1)
    mon = pd.date_range(pd.Timestamp(start), periods=n).month
    w = np.empty((12, 4, 77), "f")
    for m in range(1, 13):
        i = mon == m
        for h in range(4):
            w[m - 1, h] = ((d[i, 6 * h] - lo[i]) * (hi - lo)[i]).sum(0) / ((hi - lo)[i] ** 2).sum(0)
    assert R is None or R.shape
    return w.clip(0, 1)


def apply(a, T, S, change, like=None):
    """change[field, month, quantile, site] on the forecasts [run, site, step]. The place of a day in its month
    comes from the issued forecasts (like), so that an event outside their range receives the change of the extremes."""
    mon = months(a, T.shape)
    w = weights(a, None)
    # Rank of the day in its month, from the day-ahead forecasts of all years.
    day = (T if like is None else like)[:, :, 4:8].mean(-1)
    label = mon[:, 4]
    runs, n, steps = T.shape
    out, sun = T.copy(), S.copy()
    level = np.empty((12, len(Q), 77), "f")
    for m in range(12):
        level[m] = np.quantile(day[label == m + 1], Q, axis=0)
    for s in range(steps):
        first = 4 * (s // 4)
        use = [k for k in range(first, first + 4) if k < steps]
        mean = T[:, :, use].mean(-1) if len(use) == 4 else T[:, :, steps - 4 : steps].mean(-1)
        for m in range(12):
            r = np.flatnonzero(mon[:, s] == m + 1)
            for j in range(n):
                hi = np.interp(mean[r, j], level[m][:, j], change[0, m, :, j])
                lo = np.interp(mean[r, j], level[m][:, j], change[1, m, :, j])
                ww = w[m, s % 4, j]
                out[r, j, s] += (1 - ww) * lo + ww * hi
            sun[r, :, s] *= change[2, m, 0]
    return out, sun


def main():
    a = panel()
    models, d = changes(a)
    np.savez(PRIVATE / "climate_changes.npz", models=models, d=d)
    T, S = issued()
    rows = []
    for k, level in enumerate(LEVELS[1:], 1):
        ok = np.isfinite(d[:, k, 0, 0, 0, 0])
        c = np.nanmedian(d[ok, k], 0)
        Tn, Sn = apply(a, T, S, c)
        np.savez(RAM / f"weather_g{level}.npz", temp=Tn, sun=Sn)
        w = windows(a, Tn) - windows(a, T)
        mon = a["month"][a["anchors"]]
        rows.append(
            dict(
                level=level,
                models=ok.sum(),
                winter=w[np.isin(mon, (12, 1, 2))].mean(),
                summer=w[np.isin(mon, (6, 7, 8))].mean(),
                hottest=(windows(a, Tn).max((0, 2)) - windows(a, T).max((0, 2))).mean(),
                sun_summer=np.nanmedian(d[ok, k, 2, 5:8, 0], 0).mean(),
                sun_winter=np.nanmedian(d[ok, k, 2][:, [0, 1, 11], 0], 0).mean(),
            )
        )
        for name, mm, q in [
            ("July maximum, hottest days", 6, -1),
            ("July maximum, median day", 6, 10),
            ("January minimum, coldest days", 0, 0),
            ("January minimum, median day", 0, 10),
        ]:
            v = d[ok, k, 0 if "max" in name else 1, mm, q].mean(-1)
            print(level, name, "median", v.round(1).tolist())
    print(pd.DataFrame(rows).round(2).to_string())
    assert HOME and variant and sys


if __name__ == "__main__":
    main()
