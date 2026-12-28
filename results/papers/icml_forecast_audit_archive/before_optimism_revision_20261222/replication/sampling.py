"""UCI ElectricityLoadDiagrams20112014, doi:10.24432/C58C86, CC BY 4.0."""

import hashlib
from functools import lru_cache
from zipfile import ZipFile

import numpy as np
import pandas as pd
from inputs import paths


def sha(value):
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def load():
    p = paths()["UCI_ZIP"]
    with p.open("rb") as f:
        assert (
            hashlib.file_digest(f, "sha256").hexdigest()
            == "f6c4d0e0df12ecdb9ea008dd6eef3518adb52c559d04a9bac2e1b81dcfc8d4e1"
        )
    dates = pd.date_range("2012-01-01", "2014-12-31")
    with ZipFile(p) as z, z.open("LD2011_2014.txt") as f:
        h = pd.read_csv(
            f,
            sep=";",
            decimal=",",
            skiprows=range(1, 365 * 96 + 1),
            nrows=len(dates) * 96,
            index_col=0,
        )
    assert pd.to_datetime(h.index).equals(
        pd.date_range("2012-01-01 00:15", periods=96 * len(dates), freq="15min")
    )
    assert np.isfinite(h.to_numpy()).all() and h.to_numpy().min() >= 0
    y = h.to_numpy().reshape(len(dates), 48, 2, -1).mean(2).transpose(0, 2, 1)
    local = pd.date_range(dates[0], periods=len(dates) + 1, tz="Europe/Lisbon")
    active = (local[1:] - local[:-1]) == pd.Timedelta(days=1)
    ok = np.flatnonzero(y[:90][active[:90]].sum((0, 2)) > 0)
    order = sorted(ok, key=lambda j: sha(h.columns[j]))
    assert len(order) == 323
    y = y[:, order]
    y[~active] = np.nan
    first = pd.Timestamp("2014-01-01")
    return dates, y, np.arange(len(order)), active, first


def valid(y, active):
    n, h = y.shape
    obs = np.isfinite(y)
    c = np.r_[0, obs.ravel().cumsum()]
    cut = (np.arange(n) - 1) * h + (33 if h == 48 else 16)
    enough = (
        (c[cut] - c[cut - 7 * h] >= np.ceil(0.8 * 7 * h)) & (c[cut] > c[cut - h]) & (cut >= 7 * h)
    )
    return active & obs.all(axis=1) & enough


GAP = 15


@lru_cache(maxsize=1)
def read(source):
    if source != "uci":
        raise ValueError(f"Unknown electricity panel {source}")
    dates, y, g, active, first = load()
    g, y = g[:80], y[:, :80]
    start = dates.get_loc(first)
    t, m, h = y.shape
    assert h == 48
    cut = start * h - GAP
    g = np.unique(g, return_inverse=True)[1]
    scale = np.nanmean(y[: start - 1], axis=(0, 2))
    assert (scale > 0).all()
    day, j = np.where(
        np.column_stack([valid(y[:, k], active) for k in range(m)])
        & (np.arange(t) >= start)[:, None]
    )
    assert np.array_equal(np.unique(j), np.arange(m))
    # Exclude clock changes inside train crops too.
    y[~active] = np.nan
    x = y.transpose(1, 0, 2).reshape(m, -1).astype("float32")
    origin = day * 48 - GAP
    assert np.isfinite(y[day, j]).all()
    return dict(x=x, scale=scale, day=day, j=j, g=g, origin=origin, ends=np.array([cut, t * h]))
