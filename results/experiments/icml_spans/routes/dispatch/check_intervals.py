"""Numerical checks of the interval representation, sharp order bounds and rank."""

from itertools import permutations

import numpy as np


def gain(y, h, p, b, signal=None):
    if signal is None:
        signal = y
    budget = np.broadcast_to(np.asarray(b, dtype=float), len(y)).copy()
    final = np.zeros(len(y))
    for value, s in zip(y.T, signal.T, strict=True):
        d = np.minimum(budget, np.clip(s - h, 0, p))
        budget -= d
        final = np.maximum(final, value - d)
    return y.max(axis=1) - final


def endpoints(y, r, p, b, signal):
    z = y.max(1) - r
    last = y.shape[1] - 1 - (y[:, ::-1] > z[:, None]).argmax(1)
    prior = np.arange(y.shape[1])[None, :] < last[:, None]
    need = y[np.arange(len(y)), last] - z
    upper = np.min(np.where(y > z[:, None], signal - y + z[:, None], np.inf), axis=1)

    def feasible(h):
        return (prior * np.clip(signal - h[:, None], 0, p)).sum(1) + need <= b + 1e-12

    ok = (z >= 0) & (r <= p) & (upper >= 0) & feasible(upper)
    lo, hi = np.zeros(len(y)), np.maximum(upper, 0.0)
    for _ in range(50):
        mid = (lo + hi) / 2
        f = feasible(mid)
        lo, hi = np.where(f, lo, mid), np.where(f, mid, hi)
    return ok, hi, upper


def run():
    rng = np.random.default_rng(413)
    for p, b in [(0.2, 0.8), (0.1, 0.8), (0.5, 0.2), (0.5, 0.0), (0.25, 6.0)]:
        y = rng.uniform(0.0, 1.4, (4096, 48))
        y[::2] = np.round(y[::2], 1)
        h, r = rng.uniform(0.0, 1.5, len(y)), rng.uniform(0.0001, p * 1.1, len(y))
        lag = np.column_stack([np.zeros(len(y)), y[:, :-1]])
        for signal in [y, lag, rng.uniform(0.0, 2.0, y.shape)]:
            ok, lower, upper = endpoints(y, r, p, b, signal)
            hit = ok & (lower <= h) & (h <= upper)
            np.testing.assert_array_equal(hit, gain(y, h, p, b, signal) >= r)
            assert np.all(gain(y[ok], lower[ok], p, b, signal[ok]) >= r[ok] - 1e-9)
            assert np.all(gain(y[ok], upper[ok], p, b, signal[ok]) >= r[ok] - 1e-9)
    # Check every permutation of 120 distinct six-slot paths on 7 thresholds.
    perms = np.asarray(list(permutations(range(6))))
    for _ in range(120):
        p, b = rng.uniform(0.03, 1.0), rng.uniform(0.03, 2.0)
        y = np.sort(rng.uniform(0.0, 1.0, 6))[perms]
        for h in np.linspace(0, 1, 7):
            gains = gain(y, h, p, b)
            assert gains.min() >= gains[0] - 1e-12 and gains.max() <= gains[-1] + 1e-12
    h = np.linspace(0.0, 2.0, 32)
    y = np.column_stack([h + 0.001, np.zeros(len(h))])
    values = np.column_stack([gain(y, level, 0.2, 0.8) for level in h])
    np.testing.assert_allclose(values, np.tril(values), atol=1e-12)
    np.testing.assert_allclose(np.diag(values), 0.001, atol=1e-12)
    print("61,440 interval checks, 604,800 permutation comparisons and 32-action rank passed.")


if __name__ == "__main__":
    run()
