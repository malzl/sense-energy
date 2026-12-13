"""Reconstruct joint forecast paths and score all 13 quantiles of each target."""

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT / "code/scripts/hospital_forecast_v2"))
from common import LEVELS as TAU  # noqa: E402,F401
from score import crps13  # noqa: E402

TARGETS = ("half_hour", "daily_peak")
STATS = ("crps", "coverage80", "width80", "median_bias", "crps_kwh")
SEED = 413
SHUFFLES = 8
MODELS = {
    ("chronos", "history"): "large_c32768_none",
    ("chronos", "flag"): "large_c32768_flag",
    ("chronos", "temperature"): "large_c32768_temp",
    ("chronos", "climatology"): "large_c32768_tempclim",
    ("tree", "flag"): "lgb_long",
    ("tree", "temperature"): "lgb_long_temp",
    ("tree", "climatology"): "lgb_long_tempclim",
}


def interpolate(x, xp, yp):
    """Linear interpolation on the last dimension, keeping constant tails."""
    i = np.clip(np.searchsorted(xp, x) - 1, 0, len(xp) - 2)
    frac = np.clip((x - xp[i]) / (xp[i + 1] - xp[i]), 0, 1)
    return yp[..., i] + frac * (yp[..., i + 1] - yp[..., i])


def score(y, q, scale):
    """Per trust-day, averaged over 48 slots or a single simultaneous daily maximum."""
    assert y.shape + (13,) == q.shape and np.all(np.diff(q, axis=-1) >= -1e-8)
    raw = crps13(y.reshape(-1), q.reshape(-1, 13)).reshape(y.shape).mean(axis=-1)
    cover = ((q[..., 1] <= y) & (y <= q[..., 11])).mean(-1)
    width = (q[..., 11] - q[..., 1]).mean(-1)
    bias = (q[..., 6] - y).mean(-1)
    return np.stack(
        [100 * raw / scale, 100 * cover, 100 * width / scale, 100 * bias / scale, raw], axis=-1
    )


def two_targets(y, sums, peaks, scale):
    return np.stack((score(y, sums, scale), score(y.max(-1, keepdims=True), peaks, scale)), axis=1)


def from_paths(y, paths, levels, scale):
    """Paths have axes (day, slot, scenario). Sum sites before finding peaks."""
    q = interpolate(TAU, levels, np.sort(paths, axis=-1))
    pk = interpolate(TAU, levels, np.sort(paths.max(axis=1, keepdims=True), axis=-1))
    return two_targets(y, q, pk, scale)


def evaluate(q, obs, current, donors, scales, seed, shuffles=True):
    """Compare common ranks, the empirical copula, and shuffled site paths."""
    k = donors.shape[1]
    levels = (np.arange(k) + 0.5) / k
    z = q[current]
    scale = scales.sum()
    truth = obs[current].sum(axis=1)
    # Quantiles at the 13 levels add and commute with maxima under one common rank.
    exact = z.sum(axis=1)
    results = {"shared_exact": two_targets(truth, exact, exact.max(1, keepdims=True), scale)}
    marginals = interpolate(levels, TAU, z)
    results["shared"] = from_paths(truth, marginals.sum(axis=1), levels, scale)
    residual = (obs - q[..., 6]) / np.maximum(q[..., 11] - q[..., 1], 0.01 * scales[None, :, None])
    archive = residual[donors].transpose(0, 2, 3, 1)
    order = np.argsort(archive, axis=-1, kind="stable")
    rank = np.argsort(order, axis=-1)
    joint = np.take_along_axis(marginals, rank, axis=-1)
    assert np.array_equal(np.take_along_axis(joint, order, axis=-1), marginals)
    results["empirical"] = from_paths(truth, joint.sum(axis=1), levels, scale)
    if shuffles:
        # Whole paths preserve temporal structure. Use common permutations across models.
        rng = np.random.default_rng(seed)
        shuffled = []
        for _ in range(SHUFFLES):
            perm = rng.random((len(z), len(scales), 1, k)).argsort(-1)
            path = np.take_along_axis(joint, perm, axis=-1).sum(axis=1)
            shuffled.append(from_paths(truth, path, levels, scale))
        results["shuffled_sites"] = np.mean(shuffled, axis=0)
    return results
