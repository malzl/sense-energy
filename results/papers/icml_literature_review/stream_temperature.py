"""Stream the same public UK rectangle for every Sunday. No site data or local data access.
Use the command in review.md. The binary stream goes to a pipe. Never redirect it to a file.
"""

import io
import sys
import time

import icechunk
import numpy as np
import xarray as xr

url = "https://dynamical-ecmwf-ifs-ens.s3.us-west-2.amazonaws.com/ecmwf-ifs-ens-forecast-15-day-0-25-degree/v0.1.0.icechunk"
repo = icechunk.Repository.open(icechunk.http_storage(url))
session = repo.readonly_session("main")
ds = xr.open_zarr(session.store, chunks=None, consolidated=False)
u = ds.temperature_2m
assert tuple(u.encoding["chunks"]) == (1, 85, 51, 32, 32) and u.attrs["units"] == "degree_Celsius"
assert tuple(u.dims) == ("init_time", "lead_time", "ensemble_member", "latitude", "longitude")
lat = np.flatnonzero((u.latitude.values > 50) & (u.latitude.values <= 58))
lon = np.flatnonzero((u.longitude.values >= -4) & (u.longitude.values < 4))
assert all(len(j) == 32 and j[0] // 32 == j[-1] // 32 for j in (lat, lon))
steps = u.lead_time.values.astype("timedelta64[h]").astype(int)
sel = np.flatnonzero((steps >= 18) & (steps <= 192) & (steps % 6 == 0))
assert np.array_equal(steps[sel], np.arange(18, 193, 6))
start = np.datetime64("2024-06-02")
dates = np.arange(start, np.datetime64("2026-04-27"), np.timedelta64(7, "D"))


def send(x):
    buf = io.BytesIO()
    np.save(buf, x, allow_pickle=False)
    sys.stdout.buffer.write(buf.tell().to_bytes(8, "little"))
    sys.stdout.buffer.write(buf.getbuffer())


print(
    "public UK archive",
    len(dates),
    "dates, temperature only. Binary output to pipe.",
    file=sys.stderr,
    flush=True,
)
assert not sys.stdout.isatty()
for x in [dates, u.latitude.values[lat], u.longitude.values[lon], steps[sel]]:
    send(x)
for i, date in enumerate(dates):
    for attempt in range(3):
        try:
            a = (
                u.sel(init_time=date.astype("datetime64[ns]"))
                .isel(latitude=slice(lat[0], lat[-1] + 1), longitude=slice(lon[0], lon[-1] + 1))
                .values
            )
            assert a.shape == (85, 51, 32, 32)
            break
        except Exception as exc:
            if attempt == 2:
                print("Unavailable", date, type(exc).__name__, file=sys.stderr)
                a = np.full((85, 51, 32, 32), np.nan, dtype="float32")
            else:
                time.sleep(2**attempt)
    send(a[sel].astype("<f4"))
    if (i + 1) % 20 == 0:
        print("Runs checked", i + 1, file=sys.stderr, flush=True)
