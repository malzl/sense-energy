"""Small checks of ordering, issue-time information and score calculations."""

import numpy as np
from waiting import COEFF, TIMES, WEIGHTS, decide, features, weights


def test_stopping_no_future_inputs():
    rng = np.random.default_rng(907)
    state = rng.normal(size=(500, 16, 5))
    cost = rng.random((500, 16))
    policy = np.arange(len(cost)) < 350
    test = ~policy
    actions = decide(state, cost, policy, test)
    # No test loss can inform a decision. A forecast update strictly after
    # a particular test date's stopping time cannot change its decision either.
    cost[test] = np.nan
    altered = state.copy()
    altered[test] = np.where((TIMES[None, :, None] > actions[:, None, None]), 100.0, altered[test])
    np.testing.assert_array_equal(actions, decide(altered, cost, policy, test))


def test_predictors_exclude_future():
    rng = np.random.default_rng(3578)
    panel = rng.normal(size=(15, 399))
    for t in TIMES:
        z = panel.copy()
        z[:, 336 + t :] = np.nan
        x = features(z[:, : 336 + t], t, np.ones(15), np.ones(15))
        assert np.isfinite(x).all()
        np.testing.assert_allclose(x[:, 8], panel[:, 335 + t], rtol=1e-6)


def test_weighted_score_against_definition():
    rng = np.random.default_rng(43)
    q = np.sort(rng.normal(size=(25, 9)), axis=1)
    y = rng.normal(size=(25, 1))
    first = (abs(q - y) * WEIGHTS).sum(-1)
    second = 0.5 * (
        abs(q[:, :, None] - q[:, None, :]) * WEIGHTS[None, :, None] * WEIGHTS[None, None, :]
    ).sum((1, 2))
    np.testing.assert_allclose(first - second, ((abs(q - y) - q * COEFF) * WEIGHTS).sum(-1))


def test_joint_weights():
    g = np.arange(75) % 5
    x = np.arange(75)
    a = weights(g, x, np.stack((x, x + 5), axis=1))
    np.testing.assert_allclose(a[:, 1] - a[:, 0], 5.0)
