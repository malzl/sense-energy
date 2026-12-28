"""Daily climate projections for a box around England, from NASA NEX-GDDP-CMIP6 (0.25 degrees, SSP3-7.0).

Years: 20-year windows around the year in which each model reaches 1.5, 2, 3 and 4 degrees C of global warming
(IPCC AR6 Atlas table). The requests hold only the box, never a site. Files that exist are skipped, so the job
can stop and resume. The box stays in shared memory; the reduced statistics go to disk (climate.py).
"""

import io
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import requests
import xarray as xr

OUT = Path("/dev/shm/sense-extremes-1018/nex")
LEVELS = "https://raw.githubusercontent.com/IPCC-WG1/Atlas/main/warming-levels/CMIP6_Atlas_WarmingLevels.csv"
BASE = "https://ds.nccs.nasa.gov/thredds/ncss/grid/AMES/NEX/GDDP-CMIP6"
MODELS = {
    "ACCESS-CM2": "r1i1p1f1", "ACCESS-ESM1-5": "r1i1p1f1", "CNRM-ESM2-1": "r1i1p1f2", "EC-Earth3": "r1i1p1f1",
    "GFDL-ESM4": "r1i1p1f1", "INM-CM5-0": "r1i1p1f1", "IPSL-CM6A-LR": "r1i1p1f1", "MIROC6": "r1i1p1f1",
    "MPI-ESM1-2-HR": "r1i1p1f1", "MRI-ESM2-0": "r1i1p1f1", "NorESM2-MM": "r1i1p1f1", "UKESM1-0-LL": "r1i1p1f2",
}  # fmt: skip
FIELDS = ("tasmax", "tasmin", "rsds")
BOX = dict(north=55.9, south=49.9, west=353.9, east=361.99)


def windows():
    t = pd.read_csv(LEVELS)
    t["model"] = t.model_run.str.split("_").str[0]
    t = t.set_index("model")
    rows = []
    for m in MODELS:
        for g in (1.5, 2, 3, 4):
            y = t.loc[m, f"{g:g}_ssp370"]
            if np.isfinite(y):
                rows.append((m, g, int(y)))
    return pd.DataFrame(rows, columns=["model", "level", "year"])


def get(job):
    model, year, field = job
    path = OUT / f"{model}_{year}_{field}.npz"
    if path.exists():
        return True
    run = MODELS[model]
    scenario = "historical" if year < 2015 else "ssp370"
    for attempt in range(8):
        grid = ("gn", "gr", "gr1")[attempt % 3] if attempt else GRID.get(model, "gn")
        url = f"{BASE}/{model}/{scenario}/{run}/{field}/{field}_day_{model}_{scenario}_{run}_{grid}_{year}_v2.0.nc"
        query = dict(BOX, var=field, horizStride=1, accept="netcdf3", temporal="all")
        try:
            r = requests.get(url, params=query, timeout=180)
            if r.status_code == 200:
                with xr.open_dataset(
                    io.BytesIO(r.content), engine="scipy", decode_times=False
                ) as d:
                    x = d[field].to_numpy()
                    assert x.shape[0] >= 360 and x.shape[1:] == (25, 33), x.shape
                    GRID[model] = grid
                    x = np.round((x - 273.15) * 100 if field != "rsds" else x * 10)
                    x = np.where(np.isfinite(x), x, -32768).astype(np.int16)
                    tmp = path.with_suffix(".part.npz")
                    np.savez_compressed(tmp, x=x, lat=d.lat.to_numpy(), lon=d.lon.to_numpy())
                    tmp.replace(path)
                return True
        except Exception as e:  # retry, then report
            last = e
        else:
            last = r.status_code
        time.sleep(min(60, 2**attempt))
    print("FAILED", job, last, flush=True)
    return False


GRID = {}


def main():
    w = windows()
    w.to_csv(OUT.parent / "warming_levels.csv", index=False)
    years = {
        m: sorted({y for c in g.year for y in range(max(1995, c - 9), min(2100, c + 10) + 1)})
        for m, g in w.groupby("model")
    }
    # Models that reach 4 degrees first: they are enough to build and test the scenarios.
    warm = set(w[w.level.eq(4)].model)
    pick = {"warm": warm, "rest": set(MODELS) - warm}.get(sys.argv[-1], set(MODELS))
    jobs = [(m, y, f) for m in MODELS if m in pick for y in years[m] for f in FIELDS]
    print(
        w.pivot(index="model", columns="level", values="year").to_string(),
        len(jobs),
        "files",
        flush=True,
    )
    if (
        "early" in sys.argv
    ):  # the climate of 1950 to 1969, before most of the warming; temperature only
        jobs = [(m, y, f) for y in range(1950, 1970) for m in MODELS for f in FIELDS[:2]]
        print("early", len(jobs), "files", flush=True)
    if "--list" in sys.argv:
        return
    tic, done = time.time(), 0
    with ThreadPoolExecutor(6) as pool:
        for ok in pool.map(get, jobs):
            done += ok
            if done % 200 == 0:
                print(done, "of", len(jobs), round((time.time() - tic) / 60, 1), "min", flush=True)
    print("FINISHED", done, "of", len(jobs), flush=True)


if __name__ == "__main__":
    main()
