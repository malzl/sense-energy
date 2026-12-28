"""Daily realised weather on the 0.25 degree ERA5 grid over England (50-55 N, 5 W-2 E), local dates.

Writes code/data/interim/era5_grid_days.npz: t_mean, t_min, t_max (C), precip, snow (mm water),
wind (m/s) with axes (date, latitude, longitude). Accumulations end at the stamp and are moved back one hour.
"""

from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr

ROOT = Path(__file__).resolve().parents[3]
SOURCE = ROOT / "code/data/external/weather/era5/reanalysis"
OUT = ROOT / "code/data/interim/era5_grid_days.npz"


def month(path):
    with xr.open_dataset(path, engine="netcdf4") as d:
        t = pd.DatetimeIndex(d.valid_time.values).tz_localize("UTC")
        now = t.tz_convert("Europe/London").tz_localize(None).normalize()
        past = (t - pd.Timedelta(hours=1)).tz_convert("Europe/London").tz_localize(None).normalize()
        temp = d.t2m.to_numpy() - 273.15
        wind = np.hypot(d.u10.to_numpy(), d.v10.to_numpy())
        rows = {}
        for day in np.union1d(now, past):
            a, b = now == day, past == day
            nan = np.full(temp.shape[1:], np.nan)
            rows[day] = dict(
                n=a.sum(), m=b.sum(), t=temp[a].sum(0) if a.any() else 0 * nan, lo=temp[a].min(0) if a.any() else nan,
                hi=temp[a].max(0) if a.any() else nan, w=wind[a].sum(0) if a.any() else 0 * nan, p=1000 * d.tp.to_numpy()[b].sum(0), s=1000 * d.sf.to_numpy()[b].sum(0),
            )  # fmt: skip
        return rows, d.latitude.to_numpy(), d.longitude.to_numpy()


if __name__ == "__main__":
    files = sorted(SOURCE.glob("*.nc"))
    with ProcessPoolExecutor(6) as pool:
        parts = list(pool.map(month, files))
    days = sorted({k for p, _, _ in parts for k in p})
    out = {k: [] for k in ("t_mean", "t_min", "t_max", "wind", "precip", "snow")}
    kept = []
    for day in days:
        r = [p[day] for p, _, _ in parts if day in p]
        n, m = sum(x["n"] for x in r), sum(x["m"] for x in r)
        if n not in (23, 24, 25) or m not in (23, 24, 25):
            continue
        kept.append(day)
        out["t_mean"].append(sum(np.nan_to_num(x["t"]) for x in r) / n)
        out["wind"].append(sum(np.nan_to_num(x["w"]) for x in r) / n)
        out["t_min"].append(np.nanmin([x["lo"] for x in r], 0))
        out["t_max"].append(np.nanmax([x["hi"] for x in r], 0))
        out["precip"].append(sum(x["p"] for x in r))
        out["snow"].append(sum(x["s"] for x in r))
    lat, lon = parts[0][1], parts[0][2]
    np.savez_compressed(
        OUT,
        date=np.array(kept, dtype="datetime64[ns]"),
        lat=lat,
        lon=lon,
        **{k: np.array(v, np.float32) for k, v in out.items()},
    )
    print(len(kept), kept[0], kept[-1])
