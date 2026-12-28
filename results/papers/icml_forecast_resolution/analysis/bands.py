"""Pointwise CRPS control relative to an iid empirical CDF."""

import numpy as np
from grid_theory.experiment import minimax
from intervals import limits
from operations import assign, at_probability, project, quantiles, relax
from scipy.ndimage import gaussian_filter1d


def roots(m):
    j = np.arange(1, m + 1, dtype=float)
    a = (2 * j + 1 - np.sqrt(1 + 4 * j * (1 - j / m))) / (2 * (m + 1))
    b = 1 - a[::-1]
    assert np.all(a <= j / (m + 1) + 1.0e-13) and np.all(j / (m + 1) <= b + 1.0e-13)
    np.testing.assert_allclose((j / m - a) ** 2, a * (1 - a) / m, atol=1.0e-13)
    return a, b


def band(q, lv, m):
    l, u = roots(m)
    return at_probability(q, l, lv), at_probability(q, u, lv)


def validate(z, l, u):
    v = np.sort(z, axis=1)
    np.testing.assert_allclose(v, v.clip(l, u), atol=1.0e-9, rtol=1.0e-10)


def revise(x, mid, ecc, lo, hi, l, u, extended=True):
    rank = assign(x, mid)
    a = assign(x, ecc)
    one = relax(x, rank, lo, hi)
    # The band intervals can overlap but both endpoints are ordered by rank.
    b = relax(x, a, l, u)
    paths = dict(
        native=x,
        rank=rank,
        ecc=a,
        smooth=x + gaussian_filter1d(rank - x, 1.5, axis=-1),
        interval=one,
        band=b,
    )
    validate(b, l, u)
    if extended:
        paths["project"] = project(x, l, u)
        paths["envelope"] = minimax(x, b, l, u)[0]
        paths["fixed_envelope"] = minimax(x, x, l, u)[0]
        paths["interval_envelope"] = minimax(x, one, lo, hi)[0]
        for k in ("project", "envelope", "fixed_envelope"):
            validate(paths[k], l, u)
    return paths


def forecasts(x, q, lv, extended=True):
    n = x.shape[1]
    return revise(
        x,
        quantiles(q, n, lv),
        at_probability(q, np.arange(1, n + 1) / (n + 1), lv),
        *limits(q, lv, n),
        *band(q, lv, n),
        extended=extended,
    )
