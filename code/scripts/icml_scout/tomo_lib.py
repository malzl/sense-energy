# ruff: noqa: B905
"""Shared pieces of the tomography pilot: loading the cache, sampling the margins, scores."""

from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
V2 = ROOT / "results/experiments/hospital_forecast_v2"
OUT = ROOT / "results/experiments/icml_scout/tomography"


def load(name):
    d = OUT / "cache" / name
    cases = pd.read_parquet(d / "cases.parquet")
    parts = sorted(d.glob("part_*.npz"))
    q = np.concatenate([np.load(p)["q"] for p in parts])  # (n, 48, 103)
    agg = np.concatenate([np.load(p)["agg"] for p in parts])  # (n, K, 3, 25)
    assert len(q) == len(cases), (len(q), len(cases))
    masks = np.load(d / "masks.npy")
    meta = pd.read_csv(d / "masks.csv")
    levels, agg_levels = np.load(d / "levels.npy"), np.load(d / "agg_levels.npy")
    with np.load(V2 / "panel.npz") as f:
        y = f["y"]
    first, j = cases["first"].to_numpy(), cases.j.to_numpy()
    obs = np.stack(
        [y[a : a + 48, b] for a, b in zip(first, j)]
    )  # (n, 48), NaN where no original reading  # noqa: B905
    return dict(
        cases=cases,
        q=q,
        agg=agg,
        masks=masks,
        meta=meta,
        levels=levels,
        agg_levels=agg_levels,
        obs=obs,
    )


def margin_draws(q, levels, n, antithetic=False):
    """n stratified draws per step from the piecewise-linear quantile function: (cases, n, steps), sorted along n.

    Outside the outermost levels the quantile function is held constant.
    """
    u = (np.arange(n) + 0.5) / n
    idx = np.clip(np.searchsorted(levels, u) - 1, 0, len(levels) - 2)
    w = np.clip((u - levels[idx]) / (levels[idx + 1] - levels[idx]), 0.0, 1.0)
    lo, hi = q[:, :, idx], q[:, :, idx + 1]  # (cases, steps, n)
    return np.transpose(lo + (hi - lo) * w, (0, 2, 1))


def quantile_crps(pred, obs, levels):
    """CRPS from quantiles ``pred`` (..., L) at ``levels`` against ``obs`` (...): twice the pinball loss integrated
    over the levels (trapezoid), tails beyond the outermost levels held constant."""
    d = obs[..., None] - pred
    pin = np.where(d >= 0, levels * d, (levels - 1) * d)
    inner = np.trapezoid(pin, levels, axis=-1)
    tails = pin[..., 0] * levels[0] + pin[..., -1] * (1 - levels[-1])
    return 2 * (inner + tails)


def sample_crps(samples, obs):
    """Exact empirical CRPS of ``samples`` (..., n) against ``obs`` (...)."""
    s = np.sort(samples, axis=-1)
    n = s.shape[-1]
    term1 = np.abs(s - obs[..., None]).mean(-1)
    k = np.arange(n)
    term2 = ((2 * k - n + 1) * s).sum(-1) / n**2
    return term1 - term2


def functionals(x, masks):
    """Sum, max and min of paths ``x`` (..., steps) over each mask (K, steps): (..., K, 3)."""
    m = masks.astype(bool)
    out = np.empty(x.shape[:-1] + (len(m), 3), np.float32)
    for k, mk in enumerate(m):
        seg = x[..., mk]
        out[..., k, 0], out[..., k, 1], out[..., k, 2] = seg.sum(-1), seg.max(-1), seg.min(-1)
    return out


def energy_score(paths, obs):
    """Energy score of paths (cases, n, steps) against obs (cases, steps), Euclidean norm / sqrt(steps)."""
    n, t = paths.shape[1], paths.shape[2]
    d1 = np.sqrt(((paths - obs[:, None]) ** 2).sum(-1) / t).mean(1)
    # all pairs, in blocks to bound memory
    acc = np.zeros(len(paths))
    for a in range(n):
        acc += np.sqrt(((paths[:, a : a + 1] - paths) ** 2).sum(-1) / t).sum(1)
    return d1 - 0.5 * acc / n**2


def variogram_score(paths, obs, p=0.5, max_lag=None):
    """Variogram score of order p (Scheuerer and Hamill 2015), unit weights, optionally only lags <= max_lag."""
    t = paths.shape[2]
    out = np.zeros(len(paths))
    for lag in range(1, (max_lag or t - 1) + 1):
        e = (np.abs(paths[:, :, lag:] - paths[:, :, :-lag]) ** p).mean(1)
        o = np.abs(obs[:, lag:] - obs[:, :-lag]) ** p
        out += ((o - e) ** 2).sum(-1)
    return out
