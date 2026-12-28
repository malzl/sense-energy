"""Member-preserving weather extracts. All selection of hospital grid cells is local."""

import sys
import os
import json
import time
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import numpy as np

ROOT = Path(__file__).resolve().parents[3]
ROLL = ROOT / "results/experiments/clinical_review/profiles/rolling"
PRIV = ROLL / "private"
WX = PRIV / "ensemble"
START = np.datetime64("2022-12-07")
DAYS = np.arange(START, np.datetime64("2026-05-09"), dtype="datetime64[D]")
STEP = np.r_[np.arange(0, 145, 3), np.arange(150, 361, 6)]
AIFS = "6HPH3J7ZQ8TQSMKPXK70"
FIELDS = [
    "temperature_2m",
    "dew_point_temperature_2m",
    "wind_u_10m",
    "wind_v_10m",
    "precipitation_surface",
    "downward_short_wave_radiation_flux_surface",
]


def sites():
    return np.concatenate([np.load(PRIV / (n + ".npz"))["coords"] for n in ("main", "visit")])


def location():
    grid = np.rint((sites() - [90.0, -180.0]) * [-4.0, 4.0]).astype(int)
    ix, inv = np.unique(grid, axis=0, return_inverse=True)
    assert len(ix) == 40 and np.all(ix // 32 == [4, 22])
    return ix, inv.ravel()


def save(path, **kw):
    tmp = path.with_suffix(f".{os.getpid()}.part.npz")
    np.savez(tmp, **kw)
    tmp.replace(path)


def source_path(model, i):
    if model == "ifs":
        root = Path("/dev/shm") / f"sense-rolling-{os.getuid()}-20261221"
        candidate = root / "source" / f"{i:04d}.npz"
        return candidate if candidate.is_file() else root / "ecmwf" / candidate.name
    return WX / model / f"{i:04d}.npz"


def aifs():
    import dynamical_catalog as dc
    import xarray as xr
    import zarr

    zarr.config.set({"async.concurrency": 3})
    repo = dc.get_repository("ecmwf-aifs-ens-forecast")
    sess = repo.readonly_session(snapshot_id=AIFS)
    ds = xr.open_zarr(sess.store, chunks=None)
    assert ds.temperature_2m.encoding["chunks"] == (1, 61, 51, 32, 32)
    assert ds.latitude[128] == 58 and ds.longitude[704] == -4
    np.testing.assert_array_equal(
        ds.lead_time.values / np.timedelta64(1, "h"), np.arange(0, 361, 6)
    )
    np.testing.assert_array_equal(ds.ensemble_member.values, np.arange(51))
    assert [ds[k].attrs["units"] for k in FIELDS] == ["degree_Celsius"] * 2 + ["m s-1"] * 2 + [
        "kg m-2 s-1",
        "W m-2",
    ]
    ix, _ = location()
    ix = ix - [128, 704]
    starts = ds.init_time.values

    def read(i):
        j = int(np.searchsorted(starts, DAYS[i]))
        assert starts[j] == DAYS[i]
        chunks = []
        for k in FIELDS:
            tile = (
                ds[k]
                .isel(init_time=j, latitude=slice(128, 160), longitude=slice(704, 736))
                .to_numpy()
            )
            assert tile.shape == (61, 51, 32, 32)
            chunks.append(tile[:39, :, ix[:, 0], ix[:, 1]].astype("f"))
        z = np.stack(chunks)
        assert z.shape == (6, 39, 51, 40)
        return dict(values=z, snapshot=AIFS)

    return {i: read for i, d in enumerate(DAYS) if d >= np.datetime64("2025-07-02")}


def hindcast():
    import boto3
    from botocore.config import Config
    from numcodecs import blosc
    from scipy.spatial import cKDTree

    blosc.set_nthreads(1)
    client = boto3.Session(profile_name="eomer-nicolas").client(
        "s3",
        region_name="eu-central-1",
        config=Config(max_pool_connections=12, retries={"max_attempts": 5}),
    )

    def store(suffix):
        base = f"aifs-ens-v1/era5-00z-72h-m4{suffix}/world.zarr/"

        def fetch(k):
            return client.get_object(Bucket="eomer-weather-data", Key=base + k)["Body"].read()

        meta = json.loads(fetch(".zmetadata"))["metadata"]

        def coord(k):
            return np.frombuffer(
                blosc.decompress(fetch(k + "/0")), dtype=meta[k + "/.zarray"]["dtype"]
            )

        dates = np.datetime64("1970-01-01T00", "h") + coord("time").astype("timedelta64[h]")
        np.testing.assert_array_equal(coord("member"), np.arange(1, 5))
        np.testing.assert_array_equal(coord("step"), np.arange(6, 73, 6))

        def xyz(lat, lon):
            u, v = np.deg2rad(lat), np.deg2rad(lon)
            return np.c_[np.cos(u) * np.cos(v), np.cos(u) * np.sin(v), np.sin(u)]

        q, pt = cKDTree(xyz(coord("latitude"), coord("longitude"))).query(xyz(*sites().T))
        assert np.max(q) * 6371 < 35
        pos, inv = np.unique(pt, return_inverse=True)
        chunk = pos // 8192
        fields = ["2t", "2d", "10u", "10v", "tp", "ssrd"]
        print(
            "AIFS hindcast",
            suffix,
            dates.min(),
            dates.max(),
            len(pos),
            "cells, km",
            np.percentile(q * 6371, [50, 100]),
            flush=True,
        )

        def read(i):
            j = int(np.searchsorted(dates, DAYS[i]))
            assert dates[j] == DAYS[i]
            z = np.empty((6, 12, 4, len(pos)), dtype="f")
            for n, k in enumerate(fields):
                a = meta[k + "/.zattrs"]
                assert meta[k + "/.zarray"]["chunks"] == [1, 4, 12, 8192]
                for c in np.unique(chunk):
                    raw = fetch(f"{k}/{j}.0.0.{c}")
                    codes = np.frombuffer(blosc.decompress(raw), dtype="<i2").reshape(4, 12, 8192)
                    sel = chunk == c
                    v = codes[:, :, pos[sel] % 8192].transpose(1, 0, 2).astype("f")
                    v[v == -32768] = np.nan
                    z[n][:, :, sel] = v * a["scale_factor"] + a["add_offset"]
            z[:2] -= 273.15
            z[4] *= 1000 / 21600
            z[5] /= 21600
            return dict(values=z, inv=inv.ravel(), snapshot=base)

        return {
            int((d.astype("datetime64[D]") - START).astype(int)): read
            for d in dates
            if START <= d <= DAYS[-1]
        }

    return {**store("-2023"), **store("")}


def pull(model, workers):
    os.umask(0o077)
    (WX / model).mkdir(parents=True, exist_ok=True)
    jobs = {"aifs": aifs, "hindcast": hindcast}[model]()

    def get(i):
        path = source_path(model, i)
        if path.exists():
            return True
        for retry in range(4):
            try:
                kw = jobs[i](i)
                z = kw["values"]
                off = 1 if model == "aifs" else 0
                print_if_bad = int(np.isnan(z[:, off:]).sum())
                if print_if_bad:
                    print("raw missing", i, print_if_bad, flush=True)
                save(path, init=DAYS[i].astype("datetime64[ns]").astype("i8"), **kw)
                return True
            except Exception as exc:
                if retry == 3:
                    print("ERROR", i, type(exc).__name__, str(exc)[:155], flush=True)
                    return False
                time.sleep(2**retry)

    start = time.monotonic()
    keys = sorted(jobs)
    print(model, len(keys), DAYS[keys[0]], DAYS[keys[-1]], flush=True)
    with ThreadPoolExecutor(workers) as pool:
        complete = 0
        for j, ok in enumerate(pool.map(get, keys), 1):
            complete += ok
            if j < 4 or j % 20 == 0:
                print(
                    "ready",
                    complete,
                    "of",
                    j,
                    "elapsed",
                    round(time.monotonic() - start),
                    flush=True,
                )
    print("complete", complete, len(keys), flush=True)
    if complete != len(keys):
        raise RuntimeError("Partial weather archive, rerun to fill gaps")


if __name__ == "__main__":
    pull(sys.argv[1], int(sys.argv[2]))
