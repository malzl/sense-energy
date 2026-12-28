"""Verify isolated missing fluxes against the original same-vintage S3 GRIB messages."""

import time
from functools import lru_cache

import eccodes as ec
import numpy as np
import pandas as pd
import requests
from grid import DEST
from stream import DAYS, PREFIX, RAM, STEP, grid

from sense_energy.data.ifs_ens import select_messages

BUCKET = "https://ecmwf-forecasts.s3.eu-central-1.amazonaws.com"


def get(path, start=None, size=0):
    headers = {} if start is None else {"Range": f"bytes={start}-{start + size - 1}"}
    for attempt in range(4):
        try:
            host = (
                BUCKET
                if attempt % 2 == 0
                else "https://s3.eu-central-1.amazonaws.com/ecmwf-forecasts"
            )
            r = requests.get(host + path, headers=headers, timeout=40)
            r.raise_for_status()
            if start is not None:
                assert r.status_code == 206 and len(r.content) == size
            return r.content
        except requests.RequestException as exc:
            print(
                "Retry", type(exc).__name__, getattr(exc.response, "status_code", None), flush=True
            )
            time.sleep(2)
    raise RuntimeError(path)


@lru_cache(maxsize=20)
def index(day, step):
    stem = f"/{day}/00z/ifs/0p25/enfo/{day}000000-{step}h-enfo-ef"
    return stem, select_messages(get(stem + ".index").decode(), ["tp", "ssrd"])


def read(day, step, member, param):
    stem, records = index(day, step)
    ((start, size, _, _),) = [r for r in records if r[2:] == (param, member)]
    g = ec.codes_new_from_message(get(stem + ".grib2", start, size))
    try:
        assert ec.codes_get(g, "dataDate") == int(day)
        assert ec.codes_get(g, "dataTime") == 0
        assert ec.codes_get(g, "endStep") == step and ec.codes_get(g, "startStep") == 0
        assert ec.codes_get(g, "number") == member
        assert ec.codes_get(g, "shortName") == param
        assert ec.codes_get(g, "Ni") == 1440 and ec.codes_get(g, "Nj") == 721
        xy, _ = grid()
        rows = xy[:, 0] + 128
        lon = xy[:, 1] + 704
        col = (
            (lon - 720) - round(ec.codes_get(g, "longitudeOfFirstGridPointInDegrees") * 4)
        ) % 1440
        assert ec.codes_get(g, "latitudeOfFirstGridPointInDegrees") == 90
        values = ec.codes_get_values(g).reshape(721, 1440)[rows, col]
        assert np.isfinite(values).all() and (np.abs(values) < 1e10).all()
        return values
    finally:
        ec.codes_release(g)


def repair():
    records = []
    path_out = DEST / "weather_originals.csv"
    previous = {}
    if path_out.exists():
        for rec in pd.read_csv(path_out).dropna(subset=["negative"]).to_dict("records"):
            previous[str(rec["run"]), rec["step"], rec["member"], rec["field"]] = rec
    for i, day in enumerate(DAYS):
        if str(day.date()) not in ["2024-10-31", "2025-06-04", "2026-04-13"]:
            continue
        path = PREFIX / f"{i:04d}.npz"
        orig = RAM / "source" / path.name
        with np.load(orig if orig.exists() else path) as f:
            data = dict(f)
        z = data["values"]
        for k, param in [(4, "tp"), (5, "ssrd")]:
            missing = ~np.isfinite(z[k]) & (STEP[:, None, None] > 0) & (STEP[:, None, None] <= 228)
            for h, m in np.argwhere(missing.any(-1)):
                cells = missing[h, m]
                run = day.strftime("%Y%m%d")
                lo, hi = STEP[h - 1 : h + 1]
                if (run, hi, m, param) in previous:
                    records.append(previous[run, hi, m, param])
                    continue
                try:
                    raw = read(run, hi, m, param) - read(run, lo, m, param)
                except (RuntimeError, AssertionError) as exc:
                    print(
                        "Missing original or different metadata",
                        run,
                        hi,
                        m,
                        param,
                        type(exc).__name__,
                        flush=True,
                    )
                    records.append(
                        dict(run=run, step=hi, member=m, field=param, missing=int(cells.sum()))
                    )
                    continue
                increment = raw * (1000 if k == 4 else 1)
                rate = np.maximum(0, increment) / ((hi - lo) * 3600)
                existing = z[k, h, m]
                err = np.abs(existing - rate)
                print(
                    run,
                    hi,
                    m,
                    param,
                    cells.sum(),
                    "raw min",
                    increment[cells].min(),
                    "MAE",
                    np.nanmean(err),
                    flush=True,
                )
                # Compare the other cells in the same forecast before accepting the source.
                assert np.nanmean(err) < (1e-5 if k == 4 else 4)
                records.append(
                    dict(
                        run=run,
                        step=hi,
                        member=m,
                        field=param,
                        missing=int(cells.sum()),
                        negative=int((increment[cells] < 0).sum()),
                        min_raw=increment[cells].min(),
                        max_raw=increment[cells].max(),
                        overlap_mae=np.nanmean(err),
                    )
                )
    tmp = path_out.with_suffix(".tmp")
    pd.DataFrame(records).to_csv(tmp, index=False)
    tmp.replace(path_out)


if __name__ == "__main__":
    repair()
