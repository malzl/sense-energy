"""Read the single public 8° ECMWF tile into bounded scratch. No private content on S3."""

import os
import shutil
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd
from grid import END, load, save

ID = "ecmwf-ifs-ens-forecast-15-day-0-25-degree"
FIELDS = [
    "temperature_2m",
    "dew_point_temperature_2m",
    "wind_u_10m",
    "wind_v_10m",
    "precipitation_surface",
    "downward_short_wave_radiation_flux_surface",
]
RAM = Path("/dev/shm") / f"sense-rolling-{os.getuid()}-20261221"
DAYS = pd.date_range("2022-12-07", "2026-05-08")
STEP = np.r_[np.arange(0, 145, 3), np.arange(150, 361, 6)]
PREFIX = RAM / "ecmwf"


def grid():
    coords = np.concatenate([load(k)["coords"] for k in ["main", "visit"]])
    ij = np.rint((coords - [90, -180]) * [-4, 4]).astype(int)
    ix, inv = np.unique(ij, axis=0, return_inverse=True)
    assert np.all(ix // 32 == [4, 22]) and len(ix) == 40
    return ix - [128, 704], inv.ravel()


def download(smoke=False):
    import dynamical_catalog as dc
    import xarray as xr
    import zarr

    zarr.config.set({"async.concurrency": 4})
    RAM.mkdir(mode=0o700, exist_ok=True)
    assert RAM.owner() == Path.home().owner() and not RAM.stat().st_mode & 0o077
    PREFIX.mkdir(mode=0o700, exist_ok=True)
    info = dc._resolve(ID)
    print("Source", info["icechunk"], flush=True)
    repo = dc.get_repository(ID)
    sess = repo.readonly_session(snapshot_id="QCPM2CMWE3EYS2GWN4Y0")
    print("Read-only forecast snapshot", sess.snapshot_id, flush=True)
    ds = xr.open_zarr(sess.store, chunks=None)
    assert ds.temperature_2m.encoding["chunks"] == (1, 85, 51, 32, 32)
    assert ds.longitude[704] == -4 and ds.latitude[128] == 58
    assert (ds.lead_time.to_numpy() / np.timedelta64(1, "h") == STEP).all()
    ids = pd.DatetimeIndex(ds.init_time.to_numpy()).get_indexer(DAYS)
    assert (ids >= 0).all()
    ix, _ = grid()
    print({k: ds[k].attrs.get("units") for k in FIELDS}, flush=True)

    def get(i):
        if time.time() > END - 120:
            return False
        path = PREFIX / f"{i:04d}.npz"
        if path.exists():
            return True
        if shutil.disk_usage(PREFIX).free < 20 * 2**30:
            raise OSError("Shared memory reserve")
        arr = []
        for k in FIELDS:
            for attempt in range(5):
                try:
                    tile = (
                        ds[k]
                        .isel(
                            init_time=int(ids[i]),
                            latitude=slice(128, 160),
                            longitude=slice(704, 736),
                        )
                        .to_numpy()
                    )
                    assert tile.shape == (85, 51, 32, 32)
                    data = tile[:, :, ix[:, 0], ix[:, 1]].astype("f")
                    arr.append(data)
                    break
                except Exception:
                    if attempt == 4:
                        raise
                    time.sleep(2**attempt)
        z = np.stack(arr)
        # Some archives leave the first interval's flux blank.
        if smoke:
            for k, v in zip(FIELDS, z, strict=True):
                print(
                    k,
                    v.shape,
                    int(np.isnan(v[1:]).sum()),
                    np.nanmin(v[1:]),
                    np.nanmax(v[1:]),
                    flush=True,
                )
        save(path, init=DAYS[i].value, values=z, snapshot=np.array(str(sess.snapshot_id)))
        return True

    tic = time.monotonic()
    order = [DAYS.get_loc(d) for d in ["2025-07-01", "2023-02-11", "2026-03-29", "2024-10-27"]]
    if not smoke:
        order += [i for i in reversed(range(len(ids))) if i not in order]
    with ThreadPoolExecutor(4 if smoke else 6) as pool:
        futures = {pool.submit(get, i): i for i in order}
        for n, f in enumerate(as_completed(futures), 1):
            try:
                if not f.result():
                    continue
            except Exception as e:
                print("failed", DAYS[futures[f]], type(e).__name__, str(e)[:200], flush=True)
                continue
            if n % 25 == 0 or n <= 5:
                print(n, len(order), round(time.monotonic() - tic, 1), "s", flush=True)
    print("ready", len(list(PREFIX.glob("[0-9][0-9][0-9][0-9].npz"))), flush=True)


if __name__ == "__main__":
    download("--smoke" in __import__("sys").argv)
