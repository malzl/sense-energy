"""Ensemble calibration: CRPS formulas, the EMOS fit, ECC-Q ordering and the block interval."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from scipy.integrate import quad
from scipy.stats import norm

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts/weather"))
from ensemble_calibration import (
    block_mean,
    central_cover,
    ecc,
    emos_objective,
    ensemble_crps,
    fit_emos,
    gaussian_crps,
    member_ranks,
    observation_rank,
)


def test_gaussian_crps_matches_the_integral_of_the_squared_cdf_gap():
    mu, sigma, y = 1.3, 0.7, 2.1
    integral = quad(lambda x: (norm.cdf(x, mu, sigma) - (x >= y)) ** 2, -20, y)[0]
    integral += quad(lambda x: (norm.cdf(x, mu, sigma) - 1) ** 2, y, 20)[0]
    assert gaussian_crps(mu, sigma, y) == pytest.approx(integral, rel=1e-6)


def test_ensemble_crps_is_the_kernel_form_and_absolute_error_for_one_member():
    rng = np.random.default_rng(0)
    x, y = rng.normal(size=11), 0.4
    kernel = np.abs(x - y).mean() - 0.5 * np.abs(x[:, None] - x[None, :]).mean()
    assert ensemble_crps(x, y) == pytest.approx(kernel)
    assert ensemble_crps(np.array([3.0]), 1.0) == pytest.approx(2.0)
    # broadcasting over leading axes
    many = rng.normal(size=(4, 5, 11))
    np.testing.assert_allclose(
        ensemble_crps(many, np.zeros((4, 5))),
        [[ensemble_crps(many[i, j], 0.0) for j in range(5)] for i in range(4)],
    )


def test_emos_gradient_matches_finite_differences():
    rng = np.random.default_rng(1)
    m, v, y = rng.normal(size=50), rng.gamma(2.0, size=50), rng.normal(size=50)
    theta = np.array([0.2, 0.9, 0.5, 0.8])
    _, grad = emos_objective(theta, m, v, y)
    eps = 1e-6
    numeric = [
        (emos_objective(theta + eps * e, m, v, y)[0] - emos_objective(theta - eps * e, m, v, y)[0])
        / (2 * eps)
        for e in np.eye(4)
    ]
    np.testing.assert_allclose(grad, numeric, rtol=1e-5, atol=1e-8)


def test_emos_removes_a_bias_and_widens_an_underdispersed_ensemble():
    rng = np.random.default_rng(2)
    n = 4000
    signal = rng.normal(10, 4, size=n)
    y = signal + rng.normal(0, 1.5, size=n)
    members = signal[:, None] - 2.0 + rng.normal(0, 0.5, size=(n, 51))  # cold and too narrow
    m, v = members.mean(1), members.var(1, ddof=1)
    theta, centre = fit_emos(m, v, y)
    mu = theta[0] + theta[1] * (m - centre)
    sigma = np.sqrt(theta[2] ** 2 + theta[3] ** 2 * v)
    assert abs((y - mu).mean()) < 0.1
    assert 1.3 < sigma.mean() < 1.8
    assert gaussian_crps(mu, sigma, y).mean() < ensemble_crps(members, y).mean()


def test_ecc_keeps_member_ranks_and_uses_the_calibrated_quantiles():
    rng = np.random.default_rng(3)
    raw = rng.normal(size=(6, 51))  # six steps of one forecast
    mu, sigma = np.linspace(0, 5, 6), np.linspace(1, 2, 6)
    calibrated = ecc(raw, mu, sigma, rng)
    np.testing.assert_array_equal(
        member_ranks(calibrated, rng), member_ranks(raw, np.random.default_rng(9))
    )
    expected = mu[:, None] + sigma[:, None] * norm.ppf(np.arange(1, 52) / 52)
    np.testing.assert_allclose(np.sort(calibrated, axis=1), expected)


def test_member_ranks_break_ties_at_random_but_keep_order():
    ranks = member_ranks(np.array([2.0, 1.0, 2.0, 0.0]), np.random.default_rng(4))
    assert ranks[3] == 0 and ranks[1] == 1 and set(ranks[[0, 2]]) == {2, 3}


def test_observation_rank_and_central_cover():
    members = np.arange(1.0, 52.0)  # 1 .. 51
    rng = np.random.default_rng(5)
    assert observation_rank(members, 0.5, rng) == 0
    assert observation_rank(members, 51.5, rng) == 51
    assert observation_rank(members, 10.5, rng) == 10
    assert central_cover(members, 26.0) and not central_cover(members, 51.0)


def test_block_mean_gives_equal_site_weight_and_a_degenerate_interval_for_constants():
    days = pd.date_range("2025-06-01", periods=56, freq="D")
    site = np.repeat([0, 1], 56)
    day = np.tile(days, 2)
    values = np.where(site == 0, 1.0, 3.0)
    estimate, lo, hi, blocks = block_mean(values, site, day, "2025-06-01", draws=200)
    assert estimate == pytest.approx(2.0) and lo == pytest.approx(2.0) and hi == pytest.approx(2.0)
    assert blocks == 4
