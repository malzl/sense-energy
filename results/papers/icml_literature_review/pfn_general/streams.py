"""Identify matched forecasts without exposing any hospital identifiers in reports."""

import os
from pathlib import Path

import fresh
import numpy as np
import pandas as pd
from base_forecasts import LEVELS, TEMP, expand, percentiles
from path_model import HERE, masks

EXP = HERE.parents[3] / "results/experiments"
CACHE = EXP / "icml_scout/tomography/cache/base_c8192_test"
V2 = EXP / "hospital_forecast_v2"
JOINT = Path(os.environ.get("PATHFM_ROOT", "/tmp/paths-XcKXbusG")) / "samples"
Q13 = np.array([0.05, 0.10, 0.20, 0.25, 0.30, 0.40, 0.50, 0.60, 0.70, 0.75, 0.80, 0.90, 0.95])


def quantiles(q, n, levels=LEVELS):
    target = (np.arange(n) + 0.5) / n
    k = (np.searchsorted(levels, target) - 1).clip(0, len(levels) - 2)
    a = ((target - levels[k]) / (levels[k + 1] - levels[k])).clip(0, 1)
    return (q[..., k] + (q[..., k + 1] - q[..., k]) * a).swapaxes(1, 2)


def arrange(q, pits, n):
    x = quantiles(q, n)
    # Reuse the same earlier date for every coordinate. Jitter breaks percentile ties.
    z = pits[:, -n:] + np.random.default_rng(413).uniform(-1e-8, 1.0e-8, size=x.shape)
    return np.take_along_axis(x, z.argsort(1).argsort(1), axis=1)


def public():
    with np.load(TEMP) as fc, np.load("/tmp/sense_pfn_fresh_pathfm.npz") as joint:
        for name, ctx, y, season, fam in fresh.batches():
            b, m = y.shape
            M = masks(m)
            scale = np.abs(ctx[:, : -16 * m]).mean(1)
            assert np.all(scale > 0)
            q = fc[name + "__current"].astype(float) / scale[:, None, None]
            pit = fc[name + "__past"].astype(float)
            tm = np.zeros(len(y), dtype=int)
            assert q.shape == (len(y), m + 2 * len(M), len(LEVELS)) and pit.shape == (
                len(y),
                16,
                q.shape[1],
            )
            yield dict(
                name=name,
                group=fam,
                dates=tm,
                source="Public",
                M=M,
                q=q,
                pit=pit,
                y=y / scale[:, None],
                path=joint[name].astype(float) / scale[:, None, None],
                subset=np.arange(b),
                recent=ctx[:, -16 * m :].reshape(b, 16, m) / scale[:, None, None],
            )


def hospital():
    c = pd.read_parquet(CACHE / "cases.parquet")
    sites = pd.read_csv(V2 / "roster.csv").set_index("j")
    valid = c[c.observed.eq(48) & ~c.clock_change]
    original = pd.read_parquet(V2 / "cases/d01.parquet")
    ix = original.index[original.eligible & original.split.eq("test")]
    assert np.array_equal(
        c[["j", "first", "last"]].values, original.loc[ix, ["j", "first", "last"]].values
    )
    intervals = [
        (0, 48),
        (0, 24),
        (12, 36),
        (24, 48),
        (0, 8),
        (10, 18),
        (20, 28),
        (30, 38),
        (40, 48),
    ]
    M = np.stack([(np.arange(48) >= a) & (np.arange(48) < b) for a, b in intervals]).astype(float)
    archive = np.load(CACHE / "masks.npy")
    kk = [np.flatnonzero((archive == v).all(1))[0] for v in M]
    seq = np.load(CACHE / "levels.npy")
    ixq = np.abs(seq[None] - LEVELS[:, None]).argmin(-1)
    np.testing.assert_allclose(seq[ixq], LEVELS)
    np.testing.assert_allclose(np.load(CACHE / "agg_levels.npy"), LEVELS)
    q = np.full((len(c), 48 + len(M) * 2, len(LEVELS)), np.nan, dtype="f")
    for f in sorted(CACHE.glob("part_*.npz")):
        a = int(f.stem.split("_")[-1])
        with np.load(f) as d:
            raw = d["q"][:, :, ixq]
            agg = d["agg"][:, kk]
            q[a : a + len(raw)] = np.concatenate([raw, agg[:, :, 0], agg[:, :, 1]], axis=1)
    assert np.isfinite(q).all()
    q.sort(axis=2)
    with np.load(V2 / "panel.npz") as d:
        y = d["y"][c["first"].to_numpy()[:, None] + np.arange(48), c.j.to_numpy()[:, None]].astype(
            float
        )
    weather = np.load(V2 / "forecasts/d01/large_c32768_temp.npy", mmap_mode="r")
    rng = np.random.default_rng(413)
    for j, g in valid.groupby("j", sort=True):
        g = g.sort_values("day")
        start = g["first"].to_numpy()
        end = np.searchsorted(start + 47, g["last"].to_numpy(), side="right")
        t = np.flatnonzero(end >= 28)
        a = end[t, None] + np.arange(-28, 0)
        assert np.all((start[a] + 47) <= g["last"].to_numpy()[t, None])
        ids = g.index.to_numpy()
        scale = sites.loc[j, "scale_kwh"]
        truth = y[ids] / scale
        qj = q[ids].astype(float) / scale
        pit = percentiles(expand(truth, M), qj)
        # Reproduce the exact PathFM strata from icml_trajectories/sample.py.
        match = np.array([rng.choice(chunk) for chunk in np.array_split(np.arange(len(t)), 20)])
        path = np.load(JOINT / f"batch{20 * j:04d}.npy").astype(float) / scale
        assert path.shape == (20, 28, 48)
        assert len(weather) == len(c)
        mixed = weather[ids].astype(float).clip(min=0) / scale
        assert np.isfinite(mixed).all()
        w_pit = percentiles(truth, mixed, Q13)
        yield dict(
            name=j,
            group=sites.loc[j, "trust"],
            dates=(g.day.iloc[t] - pd.Timestamp("2025-06-01")).dt.days.to_numpy(),
            source="SENSE",
            M=M,
            q=qj[t],
            pit=pit[a],
            y=truth[t],
            subset=match,
            path=path,
            mixed=mixed[t],
            w_pit=w_pit[a],
            recent=truth[a[:, -16:]],
        )
