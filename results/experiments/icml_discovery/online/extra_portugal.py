"""Unused eligible UCI client meters, with the original sampling and time rules.

Use the original ElectricityLoadDiagrams20112014 ZIP from
https://doi.org/10.24432/C58C86 (Trindade, 2015, CC BY 4.0).
"""

import hashlib
import json
import os
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd

PUBLIC = Path(__file__).resolve().parents[2] / "icml_public"
TAU = np.array([0.05, 0.1, 0.2, 0.25, 0.3, 0.4, 0.5, 0.6, 0.7, 0.75, 0.8, 0.9, 0.95])


def source(path=None):
    f = Path(path or os.environ.get("UCI_ZIP", "/tmp/icml-iv-public/uci.zip"))
    manifest = json.loads((PUBLIC / "electricity.json").read_text())
    with f.open("rb") as stream:
        assert hashlib.file_digest(stream, "sha256").hexdigest() == manifest["source_sha256"]
    with ZipFile(f) as z, z.open("LD2011_2014.txt") as stream:
        df = pd.read_csv(stream, sep=";", decimal=",", skiprows=range(1, 365 * 96 + 1), index_col=0)
    dates = pd.date_range("2012-01-01", "2014-12-31", freq="D")
    grid = pd.date_range("2012-01-01 00:15", periods=96 * len(dates), freq="15min")
    assert pd.to_datetime(df.index, format="%Y-%m-%d %H:%M:%S").equals(grid)
    a = df.to_numpy()
    assert np.isfinite(a).all() and (a >= 0).all()
    y = a.reshape(len(dates), 48, 2, len(df.columns)).mean(2).transpose(0, 2, 1)
    local = pd.date_range(dates[0], periods=len(dates) + 1, tz="Europe/Lisbon", freq="D")
    flag = np.diff(local.asi8) != np.median(np.diff(local.asi8))
    assert dates[flag].strftime("%Y-%m-%d").tolist() == manifest["flagged_dates"]
    y[flag] = np.nan
    ids = np.asarray(df.columns, dtype=str)
    start = y[(np.arange(len(dates)) < 90) & ~flag]
    valid = np.isfinite(start).all((0, 2)) & (start.sum((0, 2)) > 0)
    index = sorted(np.flatnonzero(valid), key=lambda j: hashlib.sha256(ids[j].encode()).digest())
    assert len(index) == 323 and ids[index[:64]].tolist() == manifest["ids"]
    assert (
        hashlib.sha256(y[:, index[:64]].astype("<f8").tobytes()).hexdigest() == manifest["y_sha256"]
    )
    keep = index[64:]
    assert len(keep) == 259 and not set(ids[keep]) & set(manifest["ids"])
    return dates, y[:, keep], ids[keep]


def panel(early=False, path=None, raw=None):
    dates, y, ids = source(path) if raw is None else raw
    train, test = dates.searchsorted("2013-01-01"), dates.searchsorted("2014-01-01")
    start, stop = (train, test) if early else (test, len(dates))
    weekend = np.asarray(dates.dayofweek >= 5)
    valid = np.flatnonzero(np.isfinite(y[:, 0]).all(1))
    take = valid[(valid >= start) & (valid < stop)]
    prev = np.stack([valid[valid <= i - 2][-28:] for i in take])
    same = [v[weekend[v] == weekend[i]] for v, i in zip(prev, take, strict=True)]
    assert min(map(len, same)) >= 3 and (prev[:, -1] <= take - 2).all()
    choice = np.stack([v[np.floor((np.arange(28) + 0.5) * len(v) / 28).astype(int)] for v in same])
    for j in range(len(ids)):
        a = y[:, j]
        assert np.array_equal(np.flatnonzero(np.isfinite(a).all(1)), valid)
        scale = a[valid[valid < train - 1]].mean()
        assert scale > 0
        z = a / scale
        q = np.empty((len(take), 48, len(TAU)))
        # Retain exactly the original quantile convention, before resampling.
        sizes = np.asarray([len(v) for v in same])
        for n in np.unique(sizes):
            idx = np.flatnonzero(sizes == n)
            past = np.stack([same[i] for i in idx])
            q[idx] = np.quantile(z[past], TAU, axis=1).transpose(1, 2, 0)
        old = z[prev]
        m = pd.DataFrame(
            dict(j=j, cluster=j, day=take, b=(take - start) // 14, week=dates[take].dayofweek)
        )
        yield m, z[take], old, z[choice], old, q


if __name__ == "__main__":
    data = source()
    print("Original checksum, eligibility and non-overlap checks passed.", flush=True)
    for early in (True, False):
        count = 0
        for m, y, _old, p, _alt, q in panel(early=early, raw=data):
            assert y.shape == (363, 48) and q.shape == (363, 48, 13) and p.shape == (363, 28, 48)
            assert np.isfinite(q).all() and np.isfinite(y).all() and np.isfinite(p).all()
            count += len(m)
        print("train" if early else "test", count, flush=True)
