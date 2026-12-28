"""Verify the finite ensemble dimension constructions against direct peak gaps."""

import argparse
import itertools

import numpy as np
from demo import encode_day


def realised(y, h, grid):
    """Reductions in physical units. Indices are start, end and capacity."""
    t = len(y)
    starts, ends = np.nonzero(np.triu(np.tri(t, k=h - 1)))
    k = np.arange(t)[:, None]
    outside = (k < starts) | (k > ends)
    gaps = y.max() - np.max(y[:, None] * outside, axis=0)
    table = np.zeros((t, t, len(grid)))
    table[starts, ends] = np.minimum(gaps[:, None], grid)
    return table


def total_durations(table):
    """Four-term inversion, followed by differences between capacity levels."""
    sub = np.pad(table, ((0, 1), (1, 0), (0, 0)))
    integrated = sub[:-1, 1:] - sub[1:, 1:] - sub[:-1, :-1] + sub[1:, :-1]
    return np.diff(integrated, axis=2)


def check_lower(t, h, grid, p, rng):
    b = len(grid) - 1
    assignments = list(itertools.islice(itertools.product(range(t), range(b)), p))
    y = np.zeros((p, t))
    gaps = {}
    for row, (a, band) in zip(y, assignments, strict=False):
        size = min(h, t - a)
        g = np.sort(rng.uniform(grid[band], grid[band + 1], size))
        gaps[a, band] = g
        row[a] = grid[-1]
        row[a + 1 : a + size] = grid[-1] - g[:-1]
        row[(a + size) % t] = grid[-1] - g[-1]
    total = sum(realised(row, h, grid) for row in y)
    durations = total_durations(total)
    count = 0
    for (a, band), g in gaps.items():
        later = sum(x == a and z > band for x, z in assignments)
        pieces = durations[a, a : a + len(g), band].copy()
        pieces[0] -= later * (grid[band + 1] - grid[band])
        recovered = grid[band] + np.cumsum(pieces)
        np.testing.assert_allclose(recovered, g, rtol=0, atol=1e-11)
        count += len(g)
    assert count == sum(min(p, b * (t - j)) for j in range(h))


def check_upper(y, h, grid):
    p, t = y.shape
    b = len(grid) - 1
    total = sum(realised(row, h, grid) for row in y)
    true = total_durations(total)
    # Encode duration and start times duration for the prefix of short lengths.
    prefix = sum(2 * p <= b * (t - j) for j in range(h))
    sparse = np.zeros((p, prefix, 2))
    dense = np.zeros_like(true)
    for r, row in enumerate(y):
        low = 0
        for i, j, high in encode_day(row, h, grid[-1]):
            if j - i < prefix:
                sparse[r, j - i] = (high - low, i * (high - low))
            else:
                dense[i, j] += np.diff(np.clip(grid, low, high))
            low = high
    # Decode using only the reported numbers. Check the claimed total size.
    count = sparse.size + sum(b * (t - j) for j in range(prefix, h))
    assert count == sum(min(2 * p, b * (t - j)) for j in range(h))
    for trajectory in sparse:
        low = 0
        for delta, (length, moment) in enumerate(trajectory):
            if length > 0:
                i = round(moment / length)
                dense[i, i + delta] += np.diff(np.clip(grid, low, low + length))
                low += length
    for i in range(t):
        np.testing.assert_allclose(dense[i, i : i + h], true[i, i : i + h], rtol=0, atol=1e-11)


def check_ensembles():
    rng = np.random.default_rng(9541)
    count = 0
    for t in range(2, 10):
        for h in range(1, t):
            for b in (1, 2, 5):
                grid = np.r_[0.0, np.cumsum(rng.uniform(0.1, 1.5, b))]
                for p in sorted({1, b, max(1, b * t // 3), b * (t - h + 1), b * t, b * t + 2}):
                    check_lower(t, h, grid, p, rng)
                    y = rng.integers(0, 9, (p, t)) * grid[-1] / 8
                    check_upper(y, h, grid)
                    count += 1
    print(f"Lower and upper constructions verified in {count} settings.")


def exhaustive_chain_check():
    count = 0
    grid = np.array([0.0, 0.05, 0.2, 0.5, 1.0, 1.4, 2.0, 2.5])
    for t in range(2, 8):
        starts, ends = np.triu_indices(t)
        for readings in itertools.product([0.0, 0.5, 2.0], repeat=t):
            y = np.asarray(readings)
            exact = realised(y, t - 1, grid)[starts, ends]
            for h in range(1, t):
                legal = ends - starts < h
                for cap in (0.2, 1.0, 2.5):
                    low = 0
                    pred = np.zeros_like(exact)
                    for i, j, high in encode_day(y, h, cap):
                        assert 0 <= i <= j < t and j - i + 1 <= h and low < high <= cap
                        pred[(i >= starts) & (j <= ends)] += np.clip(grid - low, 0, high - low)
                        low = high
                    assert np.abs(pred[legal] - np.minimum(exact[legal], cap)).max() < 1e-14
                    count += 1
    print(f"Chain reconstruction verified in {count} cases.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--exhaustive", action="store_true")
    args = parser.parse_args()
    check_ensembles()
    if args.exhaustive:
        exhaustive_chain_check()
