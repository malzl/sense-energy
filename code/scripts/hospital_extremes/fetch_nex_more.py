"""Relative humidity, wind speed and precipitation for the same models, years and box as fetch_nex.py (SSP3-7.0).

python fetch_nex_more.py
"""

import io
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd
import requests
import xarray as xr
from fetch_nex import BASE, BOX, MODELS, OUT

UNIT = {"hurs": 10, "sfcWind": 100, "pr": 86400 * 10}  # tenths of %, cm/s, tenths of mm per day
GRIDS = {
    "CNRM-ESM2-1": "gr",
    "EC-Earth3": "gr",
    "IPSL-CM6A-LR": "gr",
    "GFDL-ESM4": "gr1",
    "INM-CM5-0": "gr1",
}


def get(job):
    model, year, field = job
    path = OUT / f"{model}_{year}_{field}.npz"
    if path.exists():
        return True
    run, scenario, last = MODELS[model], "historical" if year < 2015 else "ssp370", None
    first = GRIDS.get(model, "gn")
    order = [first, first] + [g for g in ("gn", "gr", "gr1") if g != first]
    for attempt in range(8):
        # Later corrections of a field carry version 1.1 or 1.2 or no version in the name.
        grid = order[attempt % 4]
        version = ("_v2.0", "_v2.0", "_v1.1", "", "_v2.0", "_v1.2", "_v2.0", "")[attempt]
        url = f"{BASE}/{model}/{scenario}/{run}/{field}/{field}_day_{model}_{scenario}_{run}_{grid}_{year}{version}.nc"
        try:
            r = requests.get(
                url,
                params=dict(BOX, var=field, horizStride=1, accept="netcdf3", temporal="all"),
                timeout=180,
            )
            if r.status_code == 200:
                with xr.open_dataset(
                    io.BytesIO(r.content), engine="scipy", decode_times=False
                ) as d:
                    x = d[field].to_numpy()
                    assert x.shape[0] >= 360 and x.shape[1:] == (25, 33), x.shape
                    x = np.where(
                        np.isfinite(x), np.clip(np.round(x * UNIT[field]), 0, 32767), -32768
                    ).astype(np.int16)
                    tmp = path.with_suffix(".part.npz")
                    np.savez_compressed(tmp, x=x, lat=d.lat.to_numpy(), lon=d.lon.to_numpy())
                    tmp.replace(path)
                return True
            last = r.status_code
        except Exception as e:  # retry, then report
            last = repr(e)[:120]
        time.sleep(1 + attempt)
    print("FAILED", job, last, flush=True)
    return False


def main():
    # Two windows per model: 1.5 deg C and its highest level. Every second year first, the other years later.
    w = pd.read_csv(OUT.parent / "warming_levels.csv").groupby("model").year.agg(["min", "max"])
    jobs, seen = [], set()
    for odd in (0, 1):
        for m, (first, last) in w.iterrows():
            for c in (int(first), int(last)):
                for y in range(c - 9 + odd, c + 11, 2):
                    for f in UNIT:
                        if (m, y, f) not in seen:
                            seen.add((m, y, f))
                            jobs.append((m, y, f))
    print(len(jobs), "files", flush=True)
    tic, done = time.time(), 0
    with ThreadPoolExecutor(16) as pool:
        for k, ok in enumerate(pool.map(get, jobs)):
            done += ok
            if k % 60 == 59:
                print(
                    time.strftime("%H:%M"),
                    done,
                    "of",
                    k + 1,
                    "of",
                    len(jobs),
                    round((time.time() - tic) / 60, 1),
                    "min",
                    flush=True,
                )
    print("FINISHED", done, "of", len(jobs), flush=True)


if __name__ == "__main__":
    main()
