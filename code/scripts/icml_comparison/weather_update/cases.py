"""Reproduce the exact published station reports, with no private electricity records."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[4]
OUT = ROOT / "results/experiments/icml_comparison/weather_update"
PAPER = ROOT / "results/papers/icml_temperature_update"
BASE = ROOT / "results/experiments/icml_comparison/recall"
sys.path.insert(0, str(ROOT / "code/scripts/icml_2027"))
import noaa  # noqa: E402


def locations():
    # Coordinates are from public NOAA station files.
    coords = []
    for r in noaa.manifest()["records"]:
        f = noaa.path_of(r)
        assert noaa.sha(f.read_bytes()) == r["sha256"]
        d = pq.read_table(f, columns=["LATITUDE", "LONGITUDE"], use_threads=False).to_pandas()
        coords.append(d.median().to_numpy())
    xy = np.array(coords)
    assert xy.shape == (64, 2) and np.isfinite(xy).all()
    return xy


def observations():
    y, _ = noaa.load()
    offsets = np.full_like(y, np.nan)
    for j, r in enumerate(noaa.manifest()["records"]):
        d = pq.read_table(
            noaa.path_of(r),
            columns=["DATE", "temperature", "temperature_Source_Code", "temperature_Quality_Code"],
            use_threads=False,
        ).to_pandas()
        q = d.temperature_Quality_Code
        s = d.temperature_Source_Code
        v = d.temperature
        keep = (
            (q.isna() | ((s == "343") & (q == "5")) | ((s == "223") & (q == "1")))
            & np.isfinite(v)
            & (v != -9999)
        )
        t = pd.DatetimeIndex(pd.to_datetime(d.DATE[keep], utc=True))
        h = (t.dayofyear - 1) * 24 + t.hour
        k = ~h.duplicated(keep="last")
        ix = h[k]
        np.testing.assert_array_equal(y[ix, j], v[keep].to_numpy()[k])
        offsets[ix, j] = t[k].minute / 60 + t[k].second / 3600
    assert np.array_equal(np.isnan(y), np.isnan(offsets))
    return y, offsets


def index(y=None):
    if y is None:
        y = noaa.load()[0]
    day = np.arange(273, 364, 2)
    ok = np.isfinite(y[day[:, None] * 24 + np.arange(-351, 48)]).all(1)
    i, j = np.nonzero(ok)
    assert len(i) == 969 and len(set(j)) == 58 and len(set(i)) == 46
    return day[i], j


def plan():
    d, j = index()
    out = []
    for day in np.arange(212, 271, 2):
        out.append((int(day), np.unique(j)))
    for day in np.unique(d):
        out.append((int(day), j[d == day]))
    assert len(out) == 76 and sum(len(k) for _, k in out) == 2709
    return out


if __name__ == "__main__":
    y, offsets = observations()
    d, j = index(y)
    print(locations().shape, len(plan()), d.min(), d.max(), len(j), np.nanmedian(offsets))
