"""Fetch only archived ECMWF IFS 2 m temperatures for public NOAA stations."""

import argparse
import datetime as dt
import logging
import os
import time
from pathlib import Path

import numpy as np
import requests
from cases import OUT, locations, plan
from dotenv import dotenv_values

HOST = "https://customer-single-runs-api.open-meteo.com/v1/forecast"
logging.disable(logging.CRITICAL)


def get(day, cycle, ix, xy, session, key):
    stamp = dt.datetime(2025, 1, 1, tzinfo=dt.UTC) + dt.timedelta(days=int(day) - 1, hours=cycle)
    lat, lon = xy[ix].T
    path = OUT / "ifs" / f"{stamp:%Y%m%d%H}.npz"
    if path.exists():
        with np.load(path) as f:
            assert np.array_equal(f["idx"], ix) and f["temp"].shape == (len(ix), 49)
        return True
    args = dict(
        latitude=",".join(f"{z:.4f}" for z in lat),
        longitude=",".join(f"{z:.4f}" for z in lon),
        elevation=",".join(["nan"] * len(ix)),
        hourly="temperature_2m",
        models="ecmwf_ifs",
        run=stamp.strftime("%Y-%m-%dT%H:%M"),
        forecast_days=4,
        cell_selection="nearest",
        timeformat="unixtime",
        timezone="GMT",
        apikey=key,
    )
    for sleep in [0, 2, 7]:
        time.sleep(sleep)
        try:
            r = session.get(HOST, params=args, timeout=(8, 50), allow_redirects=False)
        except requests.RequestException as exc:
            print("Network request failed", type(exc).__name__, flush=True)
            continue
        if r.status_code != 200:
            print("Status", r.status_code, stamp.isoformat(), flush=True)
            if r.status_code in (401, 403, 429):
                raise SystemExit(4)
            if r.status_code == 400 or r.status_code == 404:
                return False
            continue
        body = r.json()
        rows = body if isinstance(body, list) else [body]
        assert len(rows) == len(ix)
        measurement = []
        grid = []
        for k, row in enumerate(rows):
            assert row["utc_offset_seconds"] == 0 and row["hourly_units"]["temperature_2m"] == "°C"
            if "location_id" in row:
                assert row["location_id"] == k
            assert (
                np.abs(row["latitude"] - lat[k]) < 0.25 and np.abs(row["longitude"] - lon[k]) < 0.4
            )
            grid.append([row["latitude"], row["longitude"]])
            h = row["hourly"]
            times = np.asarray(h["time"])
            assert (np.diff(times) == 3600).all() and times[0] == int(stamp.timestamp()), (
                times[0],
                int(stamp.timestamp()),
            )
            start = 24 - cycle
            t = np.array(h["temperature_2m"], float)[start : start + 49]
            assert t.shape == (49,) and np.all(np.abs(t[np.isfinite(t)]) < 75)
            measurement.append(t)
        values = np.array(measurement)
        if not np.isfinite(values).any():
            return False
        tmp = path.with_suffix(".partial")
        with tmp.open("wb") as file:
            np.savez_compressed(
                file,
                idx=ix,
                temp=values,
                grid=grid,
                start=int(stamp.timestamp()),
                valid=times[start : start + 49],
            )
        tmp.replace(path)
        print(stamp.strftime("%Y%m%d%H"), len(ix), np.isfinite(values).sum(), flush=True)
        return True
    raise SystemExit("Unable to reach the archive.")


def run(pilot):
    os.umask(0o077)
    (OUT / "ifs").mkdir(exist_ok=True, parents=True)
    key = os.environ.get("OPENMETEO_API_KEY")
    if not key:
        key = dotenv_values(Path.home() / "site-agent/.env", interpolate=False).get(
            "OPENMETEO_API_KEY"
        )
    if not key:
        raise SystemExit("Credential unavailable.")
    session = requests.Session()
    xy = locations()
    jobs = plan()
    if pilot:
        jobs = jobs[30:31]
    missing = []
    for day, ix in jobs:
        for cycle in (0, 12):
            if not get(day, cycle, ix, xy, session, key):
                missing.append((day, cycle))
            time.sleep(0.2)
    print("Unresolved cycles", missing, flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--pilot", action="store_true")
    run(ap.parse_args().pilot)
