"""Chronological panels and paired, equally weighted series comparisons."""

import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from split import FIRST, LAST, OLD, PUBLIC, ROOT, reserved

OUT = ROOT / "results/experiments/icml_2027"
SNAPSHOT = "d3e7e720f4158eab03ebcb021f1cce779cd92acc"
SOURCES = {"sense": (77, FIRST, LAST), **PUBLIC}
CLOCK = [
    "2023-03-26",
    "2023-10-29",
    "2024-03-31",
    "2024-10-27",
    "2025-03-30",
    "2025-10-26",
    "2026-03-29",
]


def panel(source, final=False, raw=False):
    if source == "uci":
        from uci import load

        return load(final)
    n, start, stop = SOURCES[source]
    cutoff = pd.Timestamp(start)
    last = pd.Timestamp(stop) if final else cutoff - pd.Timedelta(days=2)
    if source == "sense":
        if raw:
            from raw_sense import load

            dates, y, roster = load()
        else:
            f = np.load(OLD / "panel.npz")
            dates = pd.DatetimeIndex(pd.to_datetime(f["wall"][::48], unit="ns"))
            y = f["y"].reshape(-1, 48, n).transpose(0, 2, 1)
            roster = pd.read_csv(OLD / "roster.csv", usecols=["j", "site", "trust"])
        keep = np.ones(n, bool) if final else ~reserved(roster.trust)
        groups = pd.factorize(roster.trust, sort=True)[0][keep]
        dates = dates[dates <= last]
        y = y[: len(dates), keep]
        active = ~dates.isin(pd.to_datetime(CLOCK))
    else:
        folder = Path(
            os.environ.get(
                "FEV_DATA",
                Path.home()
                / ".cache/huggingface/hub/datasets--autogluon--fev_datasets/snapshots"
                / SNAPSHOT,
            )
        )
        f = pq.read_table(folder / source, columns=["timestamp", "target"]).to_pandas()
        assert len(f) == n
        t = pd.DatetimeIndex(f.timestamp.iloc[0])
        assert all(t.equals(pd.DatetimeIndex(v)) for v in f.timestamp)
        steps = 48 if source == "entsoe/30T" else 24
        assert t[1] - t[0] == pd.Timedelta(days=1) / steps
        start = max(t[0].ceil("D"), cutoff - pd.Timedelta(days=1400))
        dates = pd.date_range(start, last)
        ind = t.get_indexer(pd.date_range(start, periods=len(dates) * steps, freq=t[1] - t[0]))
        assert (ind >= 0).all()
        y = np.stack([v[ind].reshape(-1, steps) for v in f.target], axis=1)
        active = np.ones(len(dates), bool)
        groups = np.arange(n)
    first = cutoff if final else cutoff - pd.Timedelta(days=366)
    return dates, y.astype(float), np.asarray(groups), active, first


def valid(y, active):
    n, h = y.shape
    obs = np.isfinite(y)
    c = np.r_[0, obs.ravel().cumsum()]
    cut = (np.arange(n) - 1) * h + (33 if h == 48 else 16)
    enough = (
        (c[cut] - c[cut - 7 * h] >= np.ceil(0.8 * 7 * h)) & (c[cut] > c[cut - h]) & (cut >= 7 * h)
    )
    return active & obs.all(axis=1) & enough


def member_crps(x, y, axis=1):
    m = x.shape[axis]
    a = np.sort(x, axis=axis)
    w = (2 * np.arange(m) + 1 - m) / m
    b = np.moveaxis(a, axis, -1)
    return (abs(b - y[..., None]) - b * w).mean(axis=-1)


def block_weights(day, j, group, draws=2000, seed=9407, block=14):
    rng = np.random.default_rng(seed)
    n = j.max() + 1
    assert np.array_equal(np.unique(j), np.arange(n))
    ng, g = np.unique(group, return_inverse=True)
    bysite = np.array([g[j == k][0] for k in range(n)])
    assert np.array_equal(bysite[j], g)
    period = (day - day.min()) // block
    a = len(ng)
    b = period.max() + 1
    # Bayesian bootstrap for trust and calendar-block means, equal site weights.
    u = rng.exponential(size=(draws, a))[:, bysite]
    v = rng.exponential(size=(draws, b))
    return u / u.sum(1, keepdims=True), v, period


def boot(values, day, j, group, draws=2000, block=14, seed=9407):
    u, v, b = block_weights(day, j, group, draws=draws, block=block, seed=seed)
    out = np.zeros((draws, values.shape[1]))
    sites = []
    for k in range(j.max() + 1):
        m = j == k
        sums = np.zeros((v.shape[1], values.shape[1]))
        np.add.at(sums, b[m], values[m])
        denom = v @ np.bincount(b[m], minlength=v.shape[1])
        out += ((v @ sums) / denom[:, None]) * u[:, k, None]
        sites.append(values[m].mean(0))
    return np.array(sites), out


def collect(source, func, final=False, raw=False):
    dates, y, groups, active, first = panel(source, final, raw)
    args = [(dates, y[:, j], active, first, j) for j in range(len(groups))]
    with ProcessPoolExecutor(
        max_workers=min(len(groups), int(os.environ.get("WORKERS", "5")))
    ) as pool:
        results = list(pool.map(func, args))
    day = np.concatenate([a[0] for a in results])
    j = np.repeat(np.arange(len(groups)), [len(a[0]) for a in results])
    return day, j, groups[j], {k: np.concatenate([a[1][k] for a in results]) for k in results[0][1]}
