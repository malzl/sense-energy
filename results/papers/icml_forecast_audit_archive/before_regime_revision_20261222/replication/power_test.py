"""Small exhaustive checks for sign-flip tails and conditional power."""

from itertools import product

import numpy as np

from power_simulation import cutoffs, positive_mass, walk_tail, ALPHA
from diagnosis import distance


def test_finite_null():
    for w in ([4, 3, 2, 1], [3, 2, 2, 1], [2, 2, 2, 2]):
        w = np.array(w)
        signs = np.array(list(product([-1, 1], repeat=len(w))))
        x = w * signs
        for p in (np.full(4, .5), np.array([.8, .4, .5, .6])):
            counts = ((x > 0) * w).sum(axis=1)
            probs = np.where(x > 0, p, 1 - p).prod(axis=1)
            np.testing.assert_allclose(positive_mass(w, p), np.bincount(counts, weights=probs))
            for h in range(1, len(w) + 2):
                reached = np.array([distance(row, h - 1) > 0 for row in x])
                np.testing.assert_allclose(walk_tail(w, p, h), probs[reached].sum())


def test_calibration():
    for w in ([4, 3, 2, 1], [2, 2, 2, 2], np.arange(24, 0, -1), np.repeat([3, 1], 12)):
        w = np.array(w)
        fair = np.full(len(w), .5)
        k, f, ma, c, g, wa = cutoffs(tuple(w))
        mean = positive_mass(w, fair)
        np.testing.assert_allclose(ma + f * mean[k], ALPHA)
        np.testing.assert_allclose(wa + g * (walk_tail(w, fair, c) - wa), ALPHA)


def test_grid_bounds():
    from power_bounds import bracket
    signs = np.array(list(product([-1, 1], repeat=5)))
    # Include an exact tie and a vanishingly small rounded magnitude.
    x = np.array([3.2, 1.4, .1, .1, .000001])
    values = signs @ x
    for s, value in zip(signs, values):
        lo, hi = bracket(s * x, grid=100)
        prob = np.mean(values >= value - 1e-12)
        assert lo - 1e-12 <= prob <= hi + 1e-12
