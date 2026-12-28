"""Exhaustive checks against finite walks and direct search over feasible vectors."""

from itertools import product

import numpy as np
from diagnosis import boundary, contrast, distance, solve


def test_reflection_boundary():
    # Enumerate paths rather than applying the binomial reflection formula.
    for n in range(1, 11):
        steps = np.array(list(product((-1, 1), repeat=n)))
        peaks = np.maximum(0, steps.cumsum(axis=1).max(axis=1))
        tails = [(peaks > c).mean() for c in range(n + 1)]
        for alpha in (0.05 / 512, 0.05 / 360, 0.05, 0.25, *tails):
            expected = next(c for c, p in enumerate(tails) if p <= alpha)
            assert boundary(n, alpha) == expected


def test_exhaustive_projection():
    # On an integer grid each threshold interval has unit length. The
    # threshold counts never split a group with equal magnitudes.
    for n in range(1, 5):
        grid = np.array(list(product((-2, -1, 0, 1, 2), repeat=n)))
        mass = np.column_stack([(grid > t).sum(1) - (grid < -t).sum(1) for t in (0, 1)])
        costs = np.abs(grid[:, None] - grid[None, :]).sum(axis=2)
        for c in range(n + 1):
            possible = (mass <= c).all(axis=1)
            optimum = costs[:, possible].min(axis=1)
            excess = np.maximum(0, mass - c)
            np.testing.assert_array_equal(optimum, excess.sum(axis=1))
            for x, best, original, removed in zip(grid, optimum, mass, excess, strict=True):
                y = solve(x, c)
                assert distance(x, c) == best == np.abs(x - y).sum()
                for t, before, loss in zip((0, 1), original, removed, strict=True):
                    after = (y > t).sum() - (y < -t).sum()
                    assert after == before - loss <= c


def test_ties_and_unequal_widths():
    assert distance(np.array([1.0, -1.0]), 0) == 0
    for x in product((0.0, 0.25, -0.25, 4.5, -4.5), repeat=3):
        x = np.asarray(x)
        for c in (0, 1, 2):
            y = solve(x, c)
            expected = 0.0
            for t, width in [(0, 0.25), (0.25, 4.25)]:
                sx = (x > t).sum() - (x < -t).sum()
                sy = (y > t).sum() - (y < -t).sum()
                assert sy <= c
                expected += width * max(0, sx - c)
            assert distance(x, c) == expected == np.abs(x - y).sum()


def test_orientation_and_coverage():
    # A fixed contrast with ties and a zero. The alternative below depends
    # arbitrarily on the whole assignment, including through its parity.
    d0 = np.array([3, -3, 0, 1, -2, 2])
    n = len(d0)
    bits = np.array(list(product((0, 1), repeat=n)))
    scores = np.zeros((n, 2, 2))
    scores[:, 0, 1] = 2 * d0
    signs = 1 - 2 * bits
    for b, s in zip(bits, signs, strict=True):
        np.testing.assert_array_equal(contrast(scores, b), s * d0)
    for alpha in (0.05, 0.125, 0.25):
        c = boundary(n, alpha)
        failures = 0
        for s in signs:
            d = d0 + s * (1 + s.prod())
            bound = distance(s * d, c)
            failures += int(bound > np.abs(d - d0).sum())
        assert failures <= alpha * len(signs)
