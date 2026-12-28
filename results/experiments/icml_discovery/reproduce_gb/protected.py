"""Reproduce the 20% British result from train.npz and test.npz. No model or data download."""

import argparse
from pathlib import Path
import numpy as np
import numba
from scipy.optimize import minimize


@numba.njit
def assign(values, preferred, cap):
    # For each descending value, select the largest available request that can receive it.
    n = len(values)
    ids = np.argsort(values)
    locked = values >= cap
    z = values.copy()
    for a in range(n - 1, -1, -1):
        v = values[ids[a]]
        if v >= cap[ids[a]]:
            continue
        pos = -1
        for b in range(n):
            if not locked[b] and cap[b] > v:
                if pos < 0 or preferred[b] > preferred[pos]:
                    pos = b
        assert pos >= 0
        z[pos] = v
        locked[pos] = True
    return z


@numba.njit
def step(x, cap, strength, niter, goal):
    # Total squared first differences, plus a quadratic cost for departures from x.
    n, m, d = x.shape
    p = x.copy()
    a = np.empty(m)
    for i in range(n):
        for epoch in range(niter):
            for parity in (0, 1):
                for t in range(parity, d, 2):
                    for j in range(m):
                        if strength < 0.0:
                            a[j] = goal[i, j, t]
                        else:
                            g = (p[i, j, t - 1] if t > 0 else 0.0) + (
                                p[i, j, t + 1] if t < d - 1 else 0.0
                            )
                            a[j] = g + strength * x[i, j, t]
                    p[i, :, t] = assign(p[i, :, t], a, cap[i])
    return p


def laws(x, power, seed):
    peak = x.max(-1)
    c = peak - power
    yield x
    yield step(x, c, 12.0, 1, x)
    yield step(x, c, 3.0, 1, x)
    v = step(x, c, 0.0, 1, x)
    yield v
    yield step(v, c, 0.0, 1, x)
    rng = np.random.default_rng(seed)
    yield step(x, c, -1.0, 1, rng.normal(size=x.shape))
    yield step(x, c, -1.0, 1, np.broadcast_to(peak[:, :, None], x.shape).copy())
    # Mix some of the original order with the common factor or local noise.
    yield step(x, c, -1.0, 1, x + 0.50 * rng.normal(size=x.shape) * x.std(1, keepdims=True))
    yield step(x, c, -1.0, 1, x + 1.50 * peak[:, :, None])


def quantities(z):
    """Last axis is time. A ramp is the largest absolute difference of successive readings."""
    return np.stack((z.max(-1), z.mean(-1), np.abs(np.diff(z, axis=-1)).max(-1)), axis=-1)


def allowance(x, budget):
    """Derive the largest reduction of the peak under a power limit of .2."""
    if not budget:
        return 0.20
    a = np.sort(x, axis=-1)[..., ::-1]
    terrain = (np.cumsum(a, axis=-1) - 0.4) / np.arange(1, x.shape[-1] + 1)
    bound = np.maximum(0.0, np.maximum(a[..., 0] - 0.2, terrain.max(-1)))
    # Retain exact ties in the presence of floating-point cancellation.
    return np.nextafter(a[..., 0] - bound, np.inf)


def block_reductions(x):
    """Peak reductions at all 332 starts and durations, from maxima outside each block."""
    top = x.max(-1, keepdims=True)
    prefix = np.maximum.accumulate(x, axis=-1)
    suffix = np.maximum.accumulate(x[..., ::-1], axis=-1)[..., ::-1]
    z = np.zeros_like(top)
    gain = []
    for k in (2, 4):
        earlier = np.concatenate((z, prefix[..., :-k]), axis=-1)
        later = np.concatenate((suffix[..., k:], z), axis=-1)
        gain.append(np.minimum(0.40 / k, top - np.maximum(earlier, later)))
    return np.concatenate(gain, axis=-1)


def scores(paths, y, seed, budget):
    """Compute mixture CRPS by direct enumeration of all member pairs."""
    blocks = []
    for lo in range(0, len(paths), 96):
        x = paths[lo : lo + 96]
        obs = quantities(y[lo : lo + 96])
        values = []
        power = allowance(x, budget)
        floor = (x.max(-1) - power)[:, :, None]
        baseline = block_reductions(x)
        for z in laws(x, power, seed + lo):
            np.testing.assert_array_equal(np.sort(z, axis=1), np.sort(x, axis=1))
            np.testing.assert_array_equal(np.maximum(z, floor), np.maximum(x, floor))
            np.testing.assert_array_equal(z >= floor, x >= floor)
            np.testing.assert_allclose(block_reductions(z), baseline, atol=1.0e-12, rtol=0.0)
            values.append(quantities(z))
        v = np.stack(values, axis=1).transpose(0, 3, 1, 2)
        err = np.abs(v - obs[:, :, None, None]).mean(-1)
        n = v.shape[2]
        gram = np.empty((len(x), 3, n, n))
        for i in range(n):
            for j in range(i + 1):
                separation = np.abs(v[:, :, i, :, None] - v[:, :, j, None, :]).mean((2, 3))
                gram[:, :, i, j] = gram[:, :, j, i] = 0.5 * (
                    err[:, :, i] + err[:, :, j] - separation
                )
        np.testing.assert_allclose(
            gram[:, 0],
            np.broadcast_to(gram[:, 0, :1, :1], gram[:, 0].shape),
            rtol=0.0,
            atol=1.0e-12,
        )
        blocks.append(gram)
    return np.concatenate(blocks)


def fit(train):
    s = train.mean(0)
    q = (s[1:] / s[1:, 0, 0, None, None]).mean(0)
    n = len(q)
    result = minimize(
        lambda w: w @ q @ w,
        np.full(n, 1.0 / n),
        jac=lambda w: 2 * q @ w,
        method="SLSQP",
        bounds=[(0.0, 1.0)] * n,
        constraints=[dict(type="eq", fun=lambda w: w.sum() - 1.0, jac=lambda w: np.ones_like(w))],
        options=dict(ftol=1.0e-13, maxiter=250),
    )
    if not result.success:
        raise RuntimeError(result.message)
    w = result.x
    # For q convex on the simplex a first-order certificate is sufficient.
    assert w @ q @ w - min(q @ w) < 1.0e-6
    return w


def interval(delta):
    """Shared exponential weights for successive pairs of test weeks."""
    blocks = np.arange(len(delta)) // 2
    w = np.random.default_rng(413).exponential(size=(3999, blocks.max() + 1))[:, blocks]
    draws = (w @ delta) / w.sum(-1)
    return np.quantile(draws, [0.025, 0.975])


def run(directory, budget=False):
    def read(label, n, seed):
        with np.load(directory / (label + ".npz"), allow_pickle=False) as f:
            h, y = f["h"], f["y"]
        if (
            h.shape != (n, 28, 168)
            or y.shape != (n, 168)
            or not np.isfinite(h).all()
            or not np.isfinite(y).all()
            or h.min() < 0
        ):
            raise ValueError(f"Unexpected panel in {label}.npz")
        return scores(h, y, seed, budget)

    w = fit(read("train", 52, 413))
    test = read("test", 313, 1709)
    before = 100 * test[:, :, 0, 0]
    after = 100 * np.einsum("j,nhjk,k->nh", w, test, w)
    print("Power and energy limits" if budget else "Power limit alone")
    np.testing.assert_allclose(before[:, 0], after[:, 0], atol=1.0e-10, rtol=0.0)
    after[:, 0] = before[:, 0]
    print("Mixture weights", np.round(w, 7))
    print("Target   Original   Updated  Improvement  Paired 95% interval for score difference")
    for j, key in enumerate(("peak", "mean", "ramp")):
        b = before[:, j].mean()
        a = after[:, j].mean()
        lo, hi = interval(after[:, j] - before[:, j])
        print(f"{key:<7} {b:9.5f} {a:9.5f} {100 * (1 - a / b):10.3f}%   [{lo:.6f}, {hi:.6f}]")
    np.testing.assert_allclose(before[:, 0], after[:, 0], atol=1.0e-10, rtol=0.0)
    return before, after


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument(
        "--budget", action="store_true", help="Also limit energy to two hours at maximum power"
    )
    args = parser.parse_args()
    run(args.directory, args.budget)
