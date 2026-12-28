"""Deployment-size CRPS for an average of two-member distributions.

Contains ECMWF open data. One random four-member archive per source run.
"""

from itertools import combinations
from math import comb

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from weather_updates import crps, interval, splits

N = 50
GRID = np.round(np.arange(0.0, 3.61, 0.1), 2)


def overlap(n):
    if n == np.inf:
        return np.array([1.0, 0.0, 0.0])
    return np.array([comb(2, r) * comb(n - 2, 2 - r) / comb(n, 2) for r in range(3)])


def pair_atoms(x):
    i, j = np.where(~np.eye(x.shape[1], dtype=bool))
    center = (x[:, i] + x[:, j]) / 2
    delta = (x[:, i] - x[:, j]) / 2
    return center, delta


def full(x, y, c):
    # The empirical distribution on every ordered pair. Sorted CRPS is exact.
    result = []
    for left in range(0, len(x), 512):
        sl = slice(left, left + 512)
        mid, delta = pair_atoms(x[sl])
        a = np.sort(mid + delta * c[sl, None], axis=1)
        n = a.shape[1]
        result.append(np.abs(a - y[sl, None]).mean(1) - a @ ((2 * np.arange(n) + 1 - n) / n**2))
    return np.concatenate(result)


def overlap_terms(x, y, c):
    m = x.shape[1]
    mid, delta = pair_atoms(x)
    a = mid + delta * c
    i, j = np.where(~np.eye(m, dtype=bool))
    r = ((i[:, None] == i) | (i[:, None] == j)).astype(int) + (
        (j[:, None] == i) | (j[:, None] == j)
    )
    # For equal unordered pairs the distance includes zeros on the diagonal.
    # Average just the upper triangle and account for its multiplicity.
    terms = []
    for h in range(3):
        ii, jj = np.where(np.triu(r == h, k=1))
        terms.append(2 * np.abs(a[:, ii] - a[:, jj]).sum(1) / (r == h).sum())
    return np.abs(a - y[:, None]).mean(1), np.stack(terms, axis=1) / 2


def check():
    rng = np.random.default_rng(42)
    x = rng.normal(size=(5, 8))
    y = rng.normal(size=len(x))
    for c in (0.0, 1.0, 1.7):
        loss = []
        for subset in combinations(range(x.shape[1]), 4):
            u = x[:, subset]
            a, b = overlap_terms(u, y, c)
            np.testing.assert_allclose(
                a - b @ overlap(4), full(u, y, np.full(len(y), c)), atol=1e-12
            )
            loss.append(a - b @ overlap(8))
        np.testing.assert_allclose(np.mean(loss, 0), full(x, y, np.full(len(y), c)), atol=1e-12)
    print("All 70 four-of-eight subsets on five synthetic cases and three scales passed.")


def select(d, x, seed):
    # One shared permutation per initialisation, independent of all outcomes.
    runs = d.valid - pd.to_timedelta(d.lead, unit="h")
    rows, run_times = pd.factorize(runs, sort=True)
    order = np.random.default_rng(seed).random((len(run_times), N)).argsort(1)
    return np.take_along_axis(x, order[rows, :4], axis=1)


def fit(d, x):
    curves = {}
    for group, g in d.groupby("group"):
        losses = []
        for c in GRID:
            a, b = overlap_terms(x[g.index], g.y.to_numpy(), c)
            losses.append(a.mean() - np.array([b.mean(0) @ overlap(n) for n in (4, N, np.inf)]))
        losses = np.array(losses)
        best = GRID[losses.argmin(0)]
        curves[group] = best
        print(
            f"group {group:4.1f} selected c (naive, corrected, infinite)",
            best,
            "predicted gain vs naive at 50",
            round(losses[losses.argmin(0)[0], 1] - losses[:, 1].min(), 6),
        )
    return curves


def gaussian(x, theta):
    # A shift and nonnegative affine function of ensemble variance.
    shift, intercept, scale = theta
    return x.mean(1) + shift, np.sqrt(intercept + scale * x.var(1, ddof=1))


def fit_gaussian(d, x):
    fits = {}
    for group, g in d.groupby("group"):
        data = x[g.index]
        y = g.y.to_numpy()

        def objective(theta, data=data, y=y):
            mu, sd = gaussian(data, theta)
            return crps(y - mu, sd).mean()

        opt = minimize(
            objective,
            [0.0, 1.0, 1.0],
            bounds=[(None, None), (0.001, None), (0, None)],
            method="L-BFGS-B",
        )
        assert opt.success
        fits[group] = opt.x
    return fits


def evaluate(d, x, curves, fits):
    y = d.y.to_numpy()
    scores = pd.DataFrame(index=d.index)
    scores["raw"] = full(x, y, np.ones(len(d)))
    for group, g in d.groupby("group"):
        xx = x[g.index]
        for c in np.unique(curves[group]):
            score = full(xx, y[g.index], np.full(len(g), c))
            for label, parameter in zip(
                ("naive", "corrected", "infinite"), curves[group], strict=True
            ):
                if parameter == c:
                    scores.loc[g.index, label] = score
        mu, sd = gaussian(xx, fits[group])
        scores.loc[g.index, "gaussian"] = crps(y[g.index] - mu, sd)
    assert np.isfinite(scores.to_numpy()).all()
    print("Mean CRPS in C", scores.mean().round(7).to_dict())
    for name in ("raw", "naive", "infinite", "gaussian"):
        print("corrected vs", name, interval(d, scores[name], scores["corrected"]))


if __name__ == "__main__":
    check()
    for name, d, x, _z in splits():
        if name == "fit":
            small = select(d, x, 20261225)
            grid_fit = fit(d, small)
            normal_fit = fit_gaussian(d, small)
        else:
            evaluate(d, x, grid_fit, normal_fit)
