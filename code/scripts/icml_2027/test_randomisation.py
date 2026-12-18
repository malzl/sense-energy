"""Numerical checks of the randomisation claims and sensitivity calculations."""

import itertools

import numpy as np
import torch
from contrast import rotations
from sparse import POLICIES, SEEDS, example, schedule, summaries


def test_focal_expectation_and_variance():
    # Enumerate every allocation for two cases. Each loss may depend on both labels.
    rng = np.random.default_rng(77)
    outcome = rng.normal(size=(2, 4, 4))
    expected = 0.25 * outcome[0].mean(axis=1) + 0.75 * outcome[1].mean(axis=0)
    assignments = list(itertools.permutations(range(4)))
    c = np.array([1, -1, -1, 1])
    vals, interactions = [], []
    for pair in itertools.product(assignments, repeat=2):
        x, y = np.array(pair)
        i, j = np.argsort(x), np.argsort(y)
        vals.append(0.25 * outcome[0, x[i], y[i]] + 0.75 * outcome[1, x[j], y[j]])
        # Under the appendix counterexample every other case has this same contrast.
        n = rotations(10, 23).T
        joint = np.vstack((x, y, n))
        pivot = c[joint]
        revisions = pivot * (x == y)
        contrast = (revisions * pivot).sum(axis=1)
        assert np.all(contrast == (x == y).sum())
        interactions.append(contrast.mean())
    np.testing.assert_allclose(np.mean(vals, axis=0), expected)
    np.testing.assert_allclose([np.mean(interactions), np.var(interactions)], [1.0, 1.0])


def test_swapping_exposure_times():
    # Under the sharp null the reported scores of each copy are fixed, and each
    # within-series flip negates only the contrast for that series.
    z = np.random.default_rng(2).normal(size=(3, 5))
    counts = 0
    for s in itertools.product([-1, 1], repeat=z.shape[1]):
        v = (z * np.array(s)).mean(axis=0)
        counts += int(np.all(v > 0) or np.all(v < 0))
    assert counts == 2


def test_contiguous_and_paired_labels():
    x = torch.arange(399).reshape(1, -1).float()
    early, late, full = [example(x, mode) for mode in ("early", "late", "contiguous")]
    assert torch.equal(early[:, 366:], late[:, 351:399])
    assert torch.equal(full[:, 351:], x[:, 336:])
    assert torch.equal(early[:, 15:351], late[:, :336])
    assert torch.equal(early[:, 15:351], full[:, 15:351])
    assert torch.isnan(early[:, 351:366]).all()


def test_sparse_budget_and_aggregation():
    rng = np.random.default_rng(71)
    j = np.repeat(np.arange(6), np.arange(2, 8))
    mask, times = schedule(j)
    assert np.all(np.bincount(j[mask]) == 1)
    for k, t in times.items():
        np.testing.assert_array_equal(
            t.sum(0),
            dict(prior=0, once=1, four=4, sparse=16, all=16)[k]
            * (mask if k != "all" else np.ones(len(j))),
        )
    outputs = {(seed, h, p): rng.random((len(j), 2)) for seed in SEEDS for h, p in POLICIES}
    out = summaries((np.arange(len(j)) * 28, j, j // 2, mask), outputs)
    assert np.isfinite(out.select_dtypes("number")).all().all()
    assert len(out) == 2 * (1 + len(SEEDS)) * len(POLICIES)
    for label, sub in out.groupby(["origin", "policy", "sample"]):
        single = sub[sub.seed != "mean"]
        row = sub[sub.seed == "mean"].iloc[0]
        np.testing.assert_allclose(row.revision, single.revision.mean())
        assert label[1] != "prior" or row.difference == 0


def test_four_fit_variance_and_lower_bound():
    # Exhaustive two-case design. A first-order component must cancel in every draw.
    perms = np.array(list(itertools.permutations(range(4))))
    a = np.repeat(perms, 24, axis=0)
    b = np.tile(perms, (24, 1))
    rng = np.random.default_rng(42)
    f = rng.normal(size=(4, 4))
    g = f - f.mean(0) - f.mean(1)[:, None] + f.mean()
    est = f[a, b].mean(axis=1)
    np.testing.assert_allclose(est.mean(), f.mean())
    np.testing.assert_allclose(est.var(), np.mean(g**2) / 3)
    np.testing.assert_allclose(est, f.mean() + g[a, b].mean(axis=1))
    # Three orthonormal contrasts on four conditions, normalised for uniform mass.
    h = np.array([[1, 1, 1], [1, -1, -1], [-1, 1, -1], [-1, -1, 1]])
    coefficients = np.einsum("mij,mik->mjk", h[a], h[b]) / 4
    np.testing.assert_allclose((coefficients**2).sum((1, 2)), 3)
    np.testing.assert_allclose(coefficients.var(0), 1 / 3)


def test_matching_draws():
    from aligned import PLANS, allocate

    j = np.repeat(np.arange(4), [4, 6, 8, 7])
    masks = [allocate(j, k) for k in PLANS]
    assert len({tuple(m) for m in masks}) == len(PLANS)
    for m in masks:
        np.testing.assert_array_equal(np.bincount(j[m]), np.ones(4))
