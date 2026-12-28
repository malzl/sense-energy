"""Finite-grid tests for any path assignment. No smoothness assumption."""

import sys
import time

import numpy as np
import pandas as pd
from paired import CADENCES, KEYS, OUT, PILOT, grid, load_data, wait_file

sys.path.insert(0, str(PILOT))
from baselines import _ranked  # noqa: E402
from numba import njit  # noqa: E402
from score_resolution import crps  # noqa: E402


@njit
def can_assign(z, r, count):
    # Find count disjoint chains in sorted columns with every move at most r.
    # Absolute difference bands permit uncrossing. Each pass takes the lowest
    # surviving chain, advancing a column whenever its value is too small.
    h, m = z.shape
    head = np.zeros(h, dtype=np.int32)
    for k in range(count):
        j = 0
        while j < h - 1:
            d = z[j, head[j]] - z[j + 1, head[j + 1]]
            if d > r:
                head[j + 1] += 1
                if head[j + 1] >= m:
                    return False
            elif d < -r:
                head[j] += 1
                if head[j] >= m:
                    return False
                j = max(0, j - 1)
            else:
                j += 1
        if k + 1 < count:
            for j in range(h):
                head[j] += 1
                if head[j] >= m:
                    return False
    return True


@njit
def floors(z):
    # Lower bisection endpoint is conservative. Same-rank paths give an upper bound.
    b, h, m = z.shape
    out = np.zeros((b, m))
    for i in range(b):
        upper = 0.0
        for t in range(1, h):
            for j in range(m):
                upper = max(upper, abs(z[i, t, j] - z[i, t - 1, j]))
        lo = 0.0
        for k in range(m):
            hi = upper
            for _ in range(24):
                r = (lo + hi) / 2
                if can_assign(z[i], r, k + 1):
                    hi = r
                else:
                    lo = r
            out[i, k] = lo
    return out


def ramp(x):
    return np.abs(np.diff(x.astype(float), axis=-1)).max(-1)


def metrics(z, draws, q, y):
    # All arguments use the same units. Time increases along axis 1 of z.
    b, h, m = z.shape
    B = np.abs(np.diff(z, axis=1)).max((1, 2))
    minsep = np.diff(z, axis=2).min((1, 2))
    gap = minsep - 2 * B
    assert (gap >= -2 * B - 1e-8).all()
    # Stronger numerical diagnostic beyond the uniform rate gap.
    d = floors(np.ascontiguousarray(z))
    ranked = ramp(_ranked(z, draws))
    np.testing.assert_array_less(d, np.sort(ranked, axis=1) + 1e-7)
    p = (np.arange(m) + 0.5) / m
    lb = 2 * ((1 - p) * (d - y[:, None]).clip(min=0)).mean(1)
    rss = crps(ranked, y)
    assert (lb <= rss + 1e-7).all()
    tail = (d - q).clip(min=0)
    # Closest quantile curve in the relaxed set. Minimum integrated CDF distance.
    clip = np.maximum(d, q)
    entropy = (q * (2 * p - 1)).mean(1)
    excess = (
        np.abs(clip[:, :, None] - q[:, None, :]).mean((1, 2))
        - (clip * (2 * p - 1)).mean(1)
        - entropy
    )
    assert (excess >= -1e-7).all()
    return dict(
        uniform_gap=(gap > 0),
        in_gap=(y > B) & (y < minsep - B),
        any_conflict=(tail > 1e-7).any(1),
        quantile_conflict=(tail > 1e-7).mean(1),
        min_wasserstein=tail.mean(1),
        min_cdf_loss=excess,
        min_realised_crps=lb,
        assigned_crps=rss,
        draw_crps=crps(ramp(draws), y),
        direct_crps=crps(q, y),
    )


def main():
    out = OUT / "diagnostics"
    out.mkdir(exist_ok=True, parents=True)
    t0 = time.monotonic()
    for key in KEYS:
        path = out / (key + ".parquet")
        if path.exists():
            continue
        data = load_data(key)
        with np.load(wait_file(OUT / "base" / (key + ".npz"))) as f:
            q, r, lev = f["q"], f["ramp"], f["lev"]
        se = data["se"]
        original = (
            np.load(wait_file(OUT / "pathfm" / (key + ".npy"))).astype(float) / se[:, None, None]
        )
        y = ramp(data["y"]) / se
        source = key.split("_")[0]
        step = int(data["minutes"]) // min(CADENCES[source])
        frames = []
        for m in [8, 16, 32]:
            values = grid(q, lev, m) / se[:, None, None]
            direct = grid(r, lev, m) / se[:, None]
            f = pd.DataFrame(metrics(values, original[:, :m], direct, y))
            f = f.assign(
                source=source,
                minutes=int(data["minutes"]),
                members=m,
                window=data["window"],
                dim=data["dim"],
                item=data["ids"],
            )
            frames.append(f)
        pd.concat(frames, ignore_index=True).to_parquet(path, index=False)
        print(key, step, round(time.monotonic() - t0, 1), flush=True)


if __name__ == "__main__":
    main()
