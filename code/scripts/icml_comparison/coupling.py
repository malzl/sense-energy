"""Bounds on the CRPS of a block mean given only marginal forecast distributions."""

import numpy as np


def measures(q, y):
    # Input has axes case, block, subinterval, decile. Represent each marginal by 20 atoms.
    assert q.shape[:-2] == y.shape and q.shape[-1] == 9 and np.isfinite(q).all()
    z = np.repeat(np.sort(q.astype(float), axis=-1), [3, 2, 2, 2, 2, 2, 2, 2, 3], axis=-1).mean(-2)
    a = np.abs(z - y[..., None]).mean(-1)
    b = np.abs(z.mean(-1) - y)
    g = (z * ((2 * np.arange(20) + 1) / 20 - 1)).mean(-1)
    score = a - g
    lo = np.maximum(0.0, b - g)
    hi = (a + b) / 2
    assert (lo[np.isfinite(y)] <= score[np.isfinite(y)] + 1e-8).all()
    assert (hi[np.isfinite(y)] + 1e-8 >= score[np.isfinite(y)]).all()
    return np.stack([lo, score, hi, b], axis=-1)
