"""All five weather forecasts of the comparison in extreme events and in warmer climates.

Fields [run, site, six-hourly step]: temp (deg C), sun_mean (W/m2), humidity_mean (0 to 1), wind_mean (m/s) and
rain_mean (mm in 6 h), as the models with all weather inputs receive them.

issued       the forecasts as they were issued
realised     ERA5 at the same places and times, at the level of the day-ahead forecasts (a perfect weather forecast)
g2 g3 g4     issued forecasts in a climate 2, 3 or 4 deg C warmer than before industry (the present is 1.5 deg C)
s2022 s2026 w2010 c2018        realised weather of the summers 2022 and 2026, of the winter 2010-11 and of
             February and March 2018, on the same dates of the test period
s2026f ...   the same event, but with the errors that the weather forecasts had on these dates of the test period
s2026g2 ...  the same event in the warmer climate

    python rich_weather.py          writes RAM/rich/<name>.npz
    python rich_weather.py events   only the events, each as soon as its ERA5 months are on disk; no file is written twice
"""

import sys

import numpy as np
import pandas as pd
import xarray as xr
from climate import NEX, apply, cells, load_window
from events import BOX, at_sites
from response import windows
from scenario_base import ERA5, PRIV, PRIVATE, RAM, panel
from weather_inputs import months, moved

FIELDS = ["temp", "sun_mean", "humidity_mean", "wind_mean", "rain_mean"]
SCALED = {"sun_mean", "wind_mean", "rain_mean"}  # moved with a factor, the others with a difference
EVENTS = {
    "s2022": (2022, (6, 7, 8, 9)),
    "s2026": (2026, (6, 7, 8, 9)),
    "w2010": (2010, (11, 12, 1, 2)),
    "c2018": (2018, (2, 3)),
}
UNIT = {"hurs": 10, "sfcWind": 100, "pr": 10}
OUT = RAM / "rich"


def issued():
    with np.load(PRIV / "main_weather.npz") as w:
        return {k: w[k] for k in FIELDS}


def humidity(t, d):
    e = lambda x: np.exp(17.625 * x / (243.04 + x))  # noqa: E731
    return np.clip(e(d) / e(t), 0, 1)


def hourly(a):
    """ERA5 of the test years at the sites: the five variables by hour, and the first hour."""
    f = PRIVATE / "era5_sites_all.npz"
    if not f.exists():
        c = ["site_code", "datetime", "t2m", "d2m", "ssrd", "u10", "v10", "tp"]
        d = pd.read_parquet(ERA5, columns=c, filters=[("site_code", "in", list(a["site"]))])
        hours = pd.date_range("2022-12-01", "2026-06-01", freq="h", tz="UTC", inclusive="left")
        g = {
            k: d.pivot(index="datetime", columns="site_code", values=k)
            .reindex(hours)[list(a["site"])]
            .to_numpy("f")
            for k in c[2:]
        }
        np.savez(
            f,
            start=hours[0].value,
            **convert(
                g["t2m"] - 273.15, g["d2m"] - 273.15, g["ssrd"] / 3600, g["u10"], g["v10"], g["tp"]
            ),
        )
    with np.load(f) as z:
        return {k: z[k] for k in FIELDS}, int(z["start"])


def convert(t, d, sun, u, v, tp):
    return dict(
        temp=t,
        sun_mean=sun,
        humidity_mean=humidity(t, d),
        wind_mean=np.hypot(u, v),
        rain_mean=np.maximum(tp, 0) * 1000,
    )


def six(x, h, k):
    """Value at hour h, or for irradiance and rain the mean or sum of the six hours before."""
    if k == "sun_mean":
        return np.stack([x[np.maximum(h - i, 0)] for i in range(6)]).mean(0)
    if k == "rain_mean":
        return np.stack([x[np.maximum(h - i, 0)] for i in range(6)]).sum(0)
    return x[h]


def clean(k, x):
    return np.clip(x, 0, 1) if k == "humidity_mean" else x if k == "temp" else np.maximum(x, 0)


def realised(a, W):
    """ERA5 in the layout of the forecasts: raw, and moved to the level of the day-ahead forecasts."""
    x, start = hourly(a)
    runs, n, steps = W["temp"].shape
    first = (a["wall"][0] - start) // (3600 * 10**9)
    h = first + 24 * np.arange(runs)[:, None] + 6 * np.arange(steps)
    ok = h < len(x["temp"])
    R, M = {}, {}
    for k in FIELDS:
        v = np.where(ok[:, :, None], six(x[k], np.minimum(h, len(x[k]) - 1), k), np.nan)
        R[k] = v.transpose(0, 2, 1).astype("f")
        M[k] = np.where(np.isfinite(R[k]), clean(k, scaled(a, W[k], R[k], k)), W[k]).astype("f")
    return R, M


def scaled(a, T, R, k):
    if k != "rain_mean":
        return moved(a, T, R, k in SCALED)
    # Rain: one factor per month and site, because single hours of the day are often dry.
    tr, te = a["split"][:2] // 48
    mon, out = months(a, T.shape), R.copy()
    for m in range(1, 13):
        days = np.flatnonzero(mon[:, 5] == m)
        days = days[(days >= tr) & (days < te)]
        f = T[days][:, :, 4:8].mean((0, 2)) / np.maximum(R[days][:, :, 4:8].mean((0, 2)), 0.01)
        hit = mon == m
        out = np.where(hit[:, None], R * f[None, :, None], out)
    return out


def more_changes(a):
    """Change per deg C of global warming, by month and site: humidity in points, wind and rain as a log ratio.

    From the window at 1.5 deg C to the window at the highest level of each model; median over the models."""
    w = pd.read_csv(RAM / "warming_levels.csv")
    ij, out = cells(a), {}
    for field, unit in UNIT.items():
        got = []
        for m, g in w.groupby("model"):
            g = g.sort_values("level")
            lo, hi = g.iloc[0], g.iloc[-1]
            v = []
            for year in (lo.year, hi.year):
                x, mon = window(m, int(year), field, ij, unit)
                if x is None:
                    break
                v.append(np.stack([np.nanmean(x[mon == s], 0) for s in range(1, 13)]))
            if len(v) == 2:
                d = (
                    v[1] - v[0]
                    if field == "hurs"
                    else np.log(np.maximum(v[1], 1e-3) / np.maximum(v[0], 1e-3))
                )
                got.append(d / (hi.level - lo.level))
        out[field] = np.stack(got)
        print(
            field,
            "models",
            len(got),
            "median change per deg C, winter and summer",
            np.median(out[field], 0)[[11, 0, 1]].mean().round(3),
            np.median(out[field], 0)[5:8].mean().round(3),
            flush=True,
        )
    return out


def window(model, year, field, ij, unit):
    """As climate.load_window, but with the years that are there (every second year at least)."""
    xs, mons = [], []
    for y in range(year - 9, year + 11):
        f = NEX / f"{model}_{y}_{field}.npz"
        if not f.exists():
            continue
        with np.load(f) as z:
            x = z["x"][:, ij[0], ij[1]].astype("f")
        x[x == -32768] = np.nan
        n = len(x)
        edges = (
            np.cumsum([30] * 11)
            if n == 360
            else np.cumsum([31, 28 + (n == 366), 31, 30, 31, 30, 31, 31, 30, 31, 30])
        )
        xs.append(x / unit)
        mons.append(1 + np.searchsorted(edges, np.arange(n), side="right"))
    return (np.concatenate(xs), np.concatenate(mons)) if len(xs) >= 8 else (None, None)


def warmer(a, W, level, d, more, like=None):
    """The weather W in a climate ``level`` deg C warmer than before industry instead of 1.5."""
    k = {2: 1, 3: 2, 4: 3}[level]
    ok = np.isfinite(d[:, k, 0, 0, 0, 0])
    T, S = apply(a, W["temp"], W["sun_mean"], np.nanmedian(d[ok, k], 0), like=like)
    out, mon = dict(temp=T, sun_mean=S), months(a, T.shape) - 1
    for f, name in (("hurs", "humidity_mean"), ("sfcWind", "wind_mean"), ("pr", "rain_mean")):
        c = np.median(more[f], 0)[mon].transpose(0, 2, 1) * (level - 1.5)  # run, site, step
        out[name] = clean(name, W[name] + c / 100 if f == "hurs" else W[name] * np.exp(c))
    return {k: v.astype("f") for k, v in out.items()}


def month_box(year, m):
    import tempfile
    import zipfile
    from pathlib import Path

    out = {}
    for tag in ("", "_more"):
        f = BOX / f"era5_{year}{m:02d}{tag}.nc"
        with tempfile.TemporaryDirectory() as folder:
            files = [f]
            if zipfile.is_zipfile(f):
                with zipfile.ZipFile(f) as z:
                    z.extractall(folder)
                files = sorted(Path(folder).glob("*.nc"))
            for g in files:
                with xr.open_dataset(g) as d:
                    out.update(
                        {
                            k: d[k].load()
                            for k in d.data_vars
                            if k in ("t2m", "ssrd", "u10", "v10", "d2m", "tp")
                        }
                    )
    return out


def event(a, W, R, M, name):
    year, use = EVENTS[name]
    hour, shape = 3600 * 10**9, W["temp"].shape
    when = a["wall"][0] + hour * (24 * np.arange(shape[0])[:, None] + 6 * np.arange(shape[2]))
    stamp, start = pd.DatetimeIndex(when.ravel()), a["wall"][a["split"][4]] - 240 * hour
    new = {k: R[k].copy() for k in FIELDS}
    for m in use:
        y = year + (m < 6 and name == "w2010")
        b, v = month_box(y, m), {}
        for k in b:
            ix, v[k] = at_sites(a, b[k])
        x = convert(
            v["t2m"] - 273.15, v["d2m"] - 273.15, v["ssrd"] / 3600, v["u10"], v["v10"], v["tp"]
        )
        pos = pd.Series(np.arange(len(ix)), index=ix)
        hit = np.flatnonzero((stamp.month == m) & (when.ravel() >= start))
        target = pd.DatetimeIndex(
            [
                pd.Timestamp(year=y, month=m, day=min(s.day, 28 if m == 2 else 31), hour=s.hour)
                for s in stamp[hit]
            ]
        )
        p = pos.reindex(target).to_numpy()
        assert np.isfinite(p).all(), (name, m)
        r, s = np.unravel_index(hit, when.shape)
        for k in FIELDS:
            new[k][r, :, s] = six(x[k], p.astype(int), k)
    hit = np.isin(months(a, shape), use) & (when >= start)
    out = {}
    for k in FIELDS:
        # The factor or difference that moved ERA5 to the level of the forecasts on the same dates.
        if k in SCALED:
            z = new[k] * factor(a, W[k], R[k], k)
        else:
            z = new[k] + (scaled(a, W[k], R[k], k) - R[k])
        out[k] = np.where(hit[:, None] & np.isfinite(z), clean(k, z), W[k]).astype("f")
    return out, hit


def factor(a, T, R, k):
    one = np.ones_like(R)
    if k == "rain_mean":
        tr, te = a["split"][:2] // 48
        mon = months(a, T.shape)
        for m in range(1, 13):
            days = np.flatnonzero(mon[:, 5] == m)
            days = days[(days >= tr) & (days < te)]
            f = T[days][:, :, 4:8].mean((0, 2)) / np.maximum(R[days][:, :, 4:8].mean((0, 2)), 0.01)
            one = np.where((mon == m)[:, None], f[None, :, None], one)
        return one
    return moved_factor(a, T, R)


def moved_factor(a, T, R):
    tr, te = a["split"][:2] // 48
    mon, out = months(a, T.shape), np.ones_like(R)
    for m in range(1, 13):
        for h in range(4):
            days = np.flatnonzero(mon[:, 4 + h] == m)
            days = days[(days >= tr) & (days < te)]
            f = T[days][:, :, 4 + h].mean(0) / np.maximum(R[days][:, :, 4 + h].mean(0), 1)
            for s in range(h, T.shape[2], 4):
                out[mon[:, s] == m, :, s] = f
    return out


def main():
    a = panel()
    OUT.mkdir(exist_ok=True, mode=0o700)
    W = issued()
    R, M = realised(a, W)
    test = slice(a["split"][4] // 48 - 1, a["split"][5] // 48)
    for k in FIELDS:
        x, r, m = (v[k][test][:, :, 4:8] for v in (W, R, M))
        ok = np.isfinite(r)
        print(
            k,
            "issued",
            x.mean().round(3),
            "ERA5",
            r[ok].mean().round(3),
            "moved",
            m.mean().round(3),
            "correlation day ahead",
            np.corrcoef(x[ok], r[ok])[0, 1].round(3),
            flush=True,
        )
    save("issued", W)
    save("realised", M)
    done = {}
    for name, (year, use) in EVENTS.items():
        files = [
            RAM / "era5" / f"era5_{year + (m < 6 and name == 'w2010')}{m:02d}_more.nc" for m in use
        ]
        if "events" in sys.argv and (
            (OUT / f"{name}f.npz").exists() or not all(f.exists() for f in files)
        ):
            continue
        x, hit = event(a, W, R, M, name)
        done[name] = x, hit
        save(name, x)
        report(a, name, x, W, hit)
        # Forecast errors of the same dates of the test period.
        f = {
            k: np.where(
                hit[:, None],
                clean(k, x[k] * ratio(W[k], M[k]) if k in SCALED else x[k] + W[k] - M[k]),
                W[k],
            ).astype("f")
            for k in FIELDS
        }
        save(name + "f", f)
    if "events" in sys.argv:
        return
    with np.load(PRIVATE / "climate_changes.npz") as z:
        d = z["d"]
    more = more_changes(a)
    np.savez(PRIVATE / "climate_changes_more.npz", **more)
    for level in (2, 3, 4):
        save(f"g{level}", warmer(a, W, level, d, more))
    for name, (x, hit) in done.items():
        for level in (2, 4):
            y = warmer(a, x, level, d, more, like=W["temp"])
            y = {k: np.where(hit[:, None], y[k], W[k]).astype("f") for k in FIELDS}
            save(f"{name}g{level}", y)
            report(a, f"{name}g{level}", y, W, hit)


def ratio(w, m):
    return np.clip((w + 1e-3) / (m + 1e-3), 0.2, 5)


def report(a, name, x, W, hit):
    q = hit[a["runs"][a["anchors"]]].any(1)
    t = windows(a, x["temp"])[q]
    print(
        name,
        "daily mean temperature: mean",
        t.mean().round(2),
        "lowest",
        t.min().round(1),
        "highest",
        t.max().round(1),
        "| issued",
        windows(a, W["temp"])[q].mean().round(2),
        "|",
        {
            k: (float(x[k][hit.any(1)].mean().round(2)), float(W[k][hit.any(1)].mean().round(2)))
            for k in FIELDS[1:]
        },
        flush=True,
    )


def save(name, x):
    for k in FIELDS:
        assert np.isfinite(x[k][-420:]).all(), (name, k)
    np.savez(OUT / f"{name}.npz", **{k: x[k].astype("f") for k in FIELDS})


if __name__ == "__main__":
    assert load_window is not None
    main()
