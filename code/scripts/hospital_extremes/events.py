"""The test period with the weather of other years: summers 2022 and 2026, winter 2010-11.

Each date of the test period receives the ERA5 temperature and irradiance of the same date in the event year, at
the level of the forecasts. The versions with g2 and g4 add the change of a climate that is 2 or 4 deg C
warmer (climate.py). All other dates keep the issued forecast.
"""

import sys
import tempfile
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr
from climate import apply
from response import windows
from scenario_base import PRIVATE, RAM, panel, realised
from weather_inputs import issued, months, moved

BOX = RAM / "era5"
EVENTS = {
    "s2022": (2022, (6, 7, 8, 9)),
    "s2026": (2026, (6, 7, 8, 9)),
    "w2010": (2010, (11, 12, 1, 2)),
}


def read(year, month):
    f = BOX / f"era5_{year}{month:02d}.nc"
    out = {}
    if zipfile.is_zipfile(f):
        # Own folder: several steps can read the same month at the same time.
        folder = tempfile.TemporaryDirectory()
        with zipfile.ZipFile(f) as z:
            z.extractall(folder.name)
        files = sorted(Path(folder.name).glob("*.nc"))
    else:
        folder, files = None, [f]
    for g in files:
        with xr.open_dataset(g) as d:
            for k in d.data_vars:
                if k in ("t2m", "ssrd"):
                    out[k] = d[k].load()
    if folder:
        folder.cleanup()
    return out["t2m"] - 273.15, out["ssrd"] / 3600


def at_sites(a, x):
    lat, lon = (xr.DataArray(v, dims="site") for v in a["coords"].T)
    t = "valid_time" if "valid_time" in x.dims else "time"
    v = x.interp(latitude=lat, longitude=lon).transpose(t, "site")
    return pd.DatetimeIndex(v[t].to_numpy()), v.to_numpy()


def main():
    a = panel()
    T, S = issued()
    R, Q = realised(a, T.shape)
    # The 00 UTC run of panel day r starts at the wall-clock midnight of that day, read as UTC.
    hour = 3600 * 10**9
    when = a["wall"][0] + hour * (24 * np.arange(T.shape[0])[:, None] + 6 * np.arange(T.shape[2]))
    if "check" in sys.argv:
        ix, v = at_sites(a, read(2025, 7)[0])
        k = np.isin(when, ix.as_unit("ns").asi8)
        r, s = np.where(k)
        e = v[np.searchsorted(ix.as_unit("ns").asi8, when[r, s])] - R[r, :, s]
        print(
            "extraction against the site table: bias",
            e.mean().round(3),
            "rmse",
            np.sqrt((e**2).mean()).round(3),
        )
    mon = months(a, T.shape)
    with np.load(PRIVATE / "climate_changes.npz") as z:
        d = z["d"]
    stamp = pd.DatetimeIndex(when.ravel())
    for name, (year, use) in EVENTS.items():
        if not all(
            (BOX / f"era5_{year + (m < 6 and name == 'w2010')}{m:02d}.nc").exists() for m in use
        ):
            print("waiting for data", name)
            continue
        start = a["wall"][a["split"][4]] - 240 * hour
        new_r, new_q = R.copy(), Q.copy()
        for m in use:
            y = year + (m < 6 and name == "w2010")
            t2, sun = read(y, m)
            ix, v = at_sites(a, t2)
            _, q = at_sites(a, sun)
            pos = pd.Series(np.arange(len(ix)), index=ix)
            hit = np.flatnonzero((stamp.month == m) & (when.ravel() >= start))
            target = pd.DatetimeIndex(
                [
                    pd.Timestamp(year=y, month=m, day=min(x.day, 28 if m == 2 else 31), hour=x.hour)
                    for x in stamp[hit]
                ]
            )
            p = pos.reindex(target).to_numpy()
            assert np.isfinite(p).all()
            p = p.astype(int)
            r, s = np.unravel_index(hit, when.shape)
            new_r[r, :, s] = v[p]
            new_q[r, :, s] = np.stack([q[np.maximum(p - k, 0)] for k in range(6)]).mean(0)
        hit = np.isin(mon, use) & (when >= start)
        Tn = np.where(hit[:, None], moved_like(a, T, R, new_r), T).astype("f")
        Sn = np.where(hit[:, None], np.maximum(moved_like(a, S, Q, new_q, True), 0), S).astype("f")
        for tag, level in [("", None), ("g2", 1), ("g4", 3)]:
            x = (Tn, Sn)
            if level:
                ok = np.isfinite(d[:, level, 0, 0, 0, 0])
                y = apply(a, *x, np.nanmedian(d[ok, level], 0), like=T)
                x = np.where(hit[:, None], y[0], T), np.where(hit[:, None], y[1], S)
            np.savez(RAM / f"weather_{name}{tag}.npz", temp=x[0].astype("f"), sun=x[1].astype("f"))
            w = windows(a, x[0])
            q = np.isin(a["month"][a["anchors"]], use)
            print(
                name + tag,
                "mean",
                w[q].mean().round(2),
                "issued",
                windows(a, T)[q].mean().round(2),
                "extremes of daily means",
                w[q].min().round(1),
                w[q].max().round(1),
                "largest value",
                x[0][hit.any(1)].max().round(1),
                flush=True,
            )


def moved_like(a, T, R, new, scale=False):
    """Move event weather with the same offsets as the realised weather of the test period."""
    base = moved(a, T, R, scale)
    return new * (base / np.maximum(R, 1)) if scale else new + (base - R)


if __name__ == "__main__":
    main()
