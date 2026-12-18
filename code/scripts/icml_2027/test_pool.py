"""Synthetic checks of the site-local CRPS pool."""

import numpy as np
import pytest
from pool import _simplex, mix_crps


@pytest.mark.parametrize("models", [1, 2, 3, 6])
def test_against_pairwise_formula_and_optimality(models):
    rng = np.random.default_rng(108)
    day = np.cumsum(rng.integers(1, 4, size=48))
    x = rng.normal(size=(len(day), models, 5, 3))
    y = rng.normal(size=(len(day), 3))
    scores, weights = mix_crps(day, x, y, window=13)
    assert weights.shape == (len(day), models, 3)
    assert scores.shape == y.shape
    assert weights.min() >= 0
    np.testing.assert_allclose(weights.sum(1), 1)

    # Independent reference E|X-y| - E|X-X'|/2 with explicit pairs.
    error = abs(x - y[:, None, None, :]).mean(axis=2)
    distance = abs(x[:, :, None, :, None, :] - x[:, None, :, None, :, :]).mean(axis=(3, 4))
    expected = (weights * error).sum(1) - 0.5 * np.einsum(
        "nijt,nit,njt->nt", distance, weights, weights
    )
    np.testing.assert_allclose(scores, expected, atol=1e-12)
    for i, d in enumerate(day):
        history = (day >= d - 14) & (day <= d - 2)
        if not history.any():
            np.testing.assert_allclose(weights[i], 1 / models)
            continue
        # A convex minimum admits no descent toward any simplex vertex.
        gradient = error[history].mean(0) - np.einsum(
            "ijt,jt->it", distance[history].mean(0), weights[i]
        )
        gap = (gradient * weights[i]).sum(0) - gradient.min(0)
        assert gap.max() < 1e-9


def test_calendar_window_embargo_and_missing_targets():
    day = np.array([4, 5, 7, 8, 9, 20], dtype=np.uint32)
    y = np.array([[0, 0], [1, 1], [0, np.nan], [1, 0], [0, 1], [1, 1]])
    x = np.broadcast_to(np.array([0, 1])[None, :, None, None], (len(day), 2, 3, 2))
    scores, w = mix_crps(day, x, y, window=3)
    # Day 9 sees days 5 and 7 only. The missing target omits just one of them.
    np.testing.assert_allclose(w[4], [[0.5, 0], [0.5, 1]])
    np.testing.assert_allclose(w[[0, 1, 5]], 0.5)
    assert np.isnan(scores[2, 1])
    changed = y.copy()
    changed[day >= 8] = 100
    _, other = mix_crps(day, x, changed, window=3)
    np.testing.assert_allclose(w, other)


def test_duplicate_models_and_perfect_vertex():
    day = np.arange(10)
    y = np.zeros((len(day), 1))
    x = np.broadcast_to(np.array([0, 1, 1, 2])[None, :, None, None], (len(day), 4, 7, 1))
    scores, w = mix_crps(day, x, y)
    np.testing.assert_allclose(w[2:, 0], 1, atol=1e-12)
    np.testing.assert_allclose(scores[2:], 0, atol=1e-12)
    scores, w = mix_crps(day, np.ones_like(x), y)
    np.testing.assert_allclose(w, 0.25)
    np.testing.assert_allclose(scores, 1)


def test_nearly_singular_faces():
    # Two almost indistinguishable CDF errors may still have different
    # gradients. Verify the optimum against the original quadratic.
    rng = np.random.default_rng(42)
    factors = rng.uniform(size=(64, 4, 5))
    factors[:, 0] = factors[:, 1] + 1e-7 * factors[:, 2]
    gram = factors @ factors.swapaxes(1, 2)
    w = _simplex(gram)
    assert w.min() >= 0
    np.testing.assert_allclose(w.sum(1), 1)
    gradient = np.einsum("bij,bj->bi", gram, w)
    gap = (w * gradient).sum(1) - gradient.min(1)
    assert (gap <= 1e-10 * gram.max(axis=(1, 2))).all()
