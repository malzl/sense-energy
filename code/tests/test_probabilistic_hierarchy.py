"""Coherent probabilistic hierarchy: summation, MinT projection, pairing and ensemble scores."""

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts/hospital_forecast"))
from probabilistic_hierarchy import (
    daily_error,
    ensemble_stats,
    exact_stats,
    grouped_paths,
    interval_sides,
    mint_projection,
    national_history,
    national_keys,
    national_rosters,
    nearest_correlation,
    normal_scores,
    pair_paths,
    pairing_draws,
    pairwise_correlation,
    reconcile,
    site_matrix,
    summing_matrix,
)

SITES = np.array(["A", "A", "B", "C", "C", "C"])


def test_summing_matrix_has_meters_then_multi_meter_sites_then_the_trust():
    S, multi = summing_matrix(SITES)
    assert multi == ["A", "C"]
    assert S.shape == (6 + 2 + 1, 6)
    np.testing.assert_array_equal(S[:6], np.eye(6))
    np.testing.assert_array_equal(S[6], [1, 1, 0, 0, 0, 0])
    np.testing.assert_array_equal(S[7], [0, 0, 0, 1, 1, 1])
    np.testing.assert_array_equal(S[8], np.ones(6))
    A = site_matrix(SITES, ["A", "B", "C"])
    np.testing.assert_array_equal(np.ones(6) @ A, [2, 1, 3])


def _residuals(rng, S, rows=400):
    bottom = rng.normal(size=(rows, S.shape[1])) * [1, 2, 1, 3, 1, 0.5]
    noise = rng.normal(scale=0.3, size=(rows, S.shape[0]))
    return bottom @ S.T + noise


def test_mint_projection_keeps_coherent_forecasts_and_bottom_series():
    rng = np.random.default_rng(0)
    S, _ = summing_matrix(SITES)
    G, lam = mint_projection(S, _residuals(rng, S))
    assert 0 <= lam <= 1
    np.testing.assert_allclose(G @ S, np.eye(6), atol=1e-8)
    coherent = rng.gamma(2.0, size=6) @ S.T
    np.testing.assert_allclose(S @ G @ coherent, coherent, atol=1e-8)


def test_reconciled_scenarios_are_coherent_and_nonnegative():
    rng = np.random.default_rng(1)
    S, _ = summing_matrix(SITES)
    G, _ = mint_projection(S, _residuals(rng, S))
    base = rng.normal(loc=1.0, size=(64, 48, S.shape[0]))
    nodes, share = reconcile(base, S, G)
    bottom = nodes[..., :6]
    assert (bottom >= 0).all() and 0 < share < 1
    np.testing.assert_allclose(bottom @ S.T, nodes, atol=1e-10)
    np.testing.assert_allclose(nodes[..., -1], bottom.sum(axis=2), atol=1e-10)


def test_grouped_paths_share_member_order_within_a_site_only():
    rng = np.random.default_rng(2)
    ranks = np.tile(np.arange(32)[:, None, None], (1, 48, 6))
    out = grouped_paths(ranks, SITES, rng)
    np.testing.assert_array_equal(out[:, :, 0], out[:, :, 1])
    np.testing.assert_array_equal(out[:, :, 3], out[:, :, 5])
    assert not np.array_equal(out[:, :, 0], out[:, :, 2])
    assert not np.array_equal(out[:, :, 2], out[:, :, 3])
    # every series keeps its own members and its path over the day
    np.testing.assert_array_equal(np.sort(out, axis=0), np.sort(ranks, axis=0))
    np.testing.assert_array_equal(out[:, 0, :], out[:, 47, :])


def test_ensemble_scores_reduce_to_absolute_error_for_a_point_mass():
    observed = np.arange(48, dtype=float)[:, None] * [1.0, 2.0]
    draws = np.broadcast_to(observed + 3.0, (16, 48, 2))
    stats = ensemble_stats(draws, observed)
    np.testing.assert_allclose(stats["crps"], [3.0 * 48, 3.0 * 48])
    np.testing.assert_allclose(stats["abs_error"], [3.0 * 48, 3.0 * 48])
    np.testing.assert_array_equal(stats["coverage80"], [0, 0])
    np.testing.assert_allclose(stats["energy"], observed.sum(0))


def test_ensemble_crps_matches_the_joint_trust_score():
    from copula_scores import _scalar_scores

    rng = np.random.default_rng(3)
    draws = rng.gamma(3.0, size=(512, 48, 1))
    observed = rng.gamma(3.0, size=(48, 1))
    stats = ensemble_stats(draws, observed)
    reference = _scalar_scores(draws[:, :, 0], observed[:, 0], "x")
    assert stats["crps"][0] == pytest.approx(48 * reference["x_crps_kwh"])
    assert stats["coverage80"][0] == pytest.approx(48 * reference["x_coverage80"])
    assert stats["width80"][0] == pytest.approx(48 * reference["x_width80_kwh"])


def test_exact_quantile_scores_of_a_point_forecast():
    levels = [0.05, 0.1, 0.5, 0.9, 0.95]
    observed = np.full((48, 2), 10.0)
    q = np.full((48, 2, 5), 12.0)
    stats = exact_stats(q, observed, levels)
    np.testing.assert_allclose(stats["crps"], [96.0, 96.0])
    np.testing.assert_allclose(stats["width80"], [0.0, 0.0])


def test_quantiles_after_summing_are_narrower_than_summed_quantiles():
    """The reason to sum scenarios: independent parts do not reach their 90th percentiles
    together, so the 90th percentile of the sum is below the sum of 90th percentiles."""
    rng = np.random.default_rng(4)
    parts = rng.normal(size=(20000, 5))
    summed_q90 = np.quantile(parts, 0.9, axis=0).sum()
    q90_of_sum = np.quantile(parts.sum(axis=1), 0.9)
    assert q90_of_sum < 0.6 * summed_q90
    # perfectly dependent parts reach them together
    together = np.repeat(parts[:, :1], 5, axis=1)
    assert np.quantile(together.sum(axis=1), 0.9) == pytest.approx(
        np.quantile(together, 0.9, axis=0).sum()
    )


def test_nearest_correlation_keeps_a_valid_matrix_and_repairs_an_invalid_one():
    valid = np.array([[1.0, 0.3, 0.1], [0.3, 1.0, 0.2], [0.1, 0.2, 1.0]])
    np.testing.assert_allclose(nearest_correlation(valid), valid, atol=1e-6)
    invalid = np.array([[1.0, 0.9, -0.9], [0.9, 1.0, 0.9], [-0.9, 0.9, 1.0]])
    assert np.linalg.eigvalsh(invalid).min() < 0
    repaired = nearest_correlation(invalid)
    np.testing.assert_allclose(np.diag(repaired), 1.0)
    np.testing.assert_allclose(repaired, repaired.T)
    assert np.linalg.eigvalsh(repaired).min() > 0
    np.linalg.cholesky(repaired)
    # closer to the input than the identity is
    assert np.linalg.norm(repaired - invalid) < np.linalg.norm(np.eye(3) - invalid)


def test_pairwise_correlation_uses_common_days_and_zeroes_thin_pairs():
    rng = np.random.default_rng(5)
    common = rng.normal(size=200)
    a = common + 0.5 * rng.normal(size=200)
    b = common + 0.5 * rng.normal(size=200)
    c = rng.normal(size=200)
    c[20:] = np.nan  # only 20 days in common with the others
    scores = normal_scores(np.column_stack([a, b, c]))
    assert scores.notna().sum().tolist() == [200, 200, 20]
    corr, days = pairwise_correlation(scores, min_days=30)
    assert corr[0, 1] > 0.6 and corr[0, 2] == 0 and corr[1, 2] == 0
    assert days.tolist() == [[200, 200, 20], [200, 200, 20], [20, 20, 20]]


def test_daily_error_is_zero_at_the_median_and_signed():
    levels = [0.1, 0.5, 0.9]
    q = np.tile(np.array([8.0, 10.0, 12.0]), (2, 48, 1))
    observed = np.full((2, 48), 10.0)
    observed[1] += 2.0
    np.testing.assert_allclose(daily_error(observed, q, levels), [0.0, 96.0 / 192.0])


def test_pair_paths_keeps_each_trusts_paths_and_follows_the_draw_ranks():
    rng = np.random.default_rng(6)
    parts = [rng.gamma(2.0, size=(64, 48)) * (k + 1) for k in range(3)]
    normals = rng.standard_normal((64, 3))
    corr = np.array([[1.0, 0.5, 0.2], [0.5, 1.0, 0.4], [0.2, 0.4, 1.0]])
    draws = pairing_draws(normals, corr)
    np.testing.assert_array_equal(draws["independent"], normals)
    for z in draws.values():
        paired = pair_paths(parts, z)
        assert paired.shape == (64, 48, 3)
        for k, p in enumerate(parts):
            # the same set of whole paths, reordered
            np.testing.assert_array_equal(np.sort(paired[:, :, k].sum(1)), np.sort(p.sum(1)))
            rank_total = np.argsort(np.argsort(paired[:, :, k].sum(1)))
            rank_draw = np.argsort(np.argsort(z[:, k], kind="stable"), kind="stable")
            np.testing.assert_array_equal(rank_total, rank_draw)
    # comonotone pairing gives the widest spread of the national daily total
    totals = {name: pair_paths(parts, z).sum(axis=(1, 2)) for name, z in draws.items()}
    assert totals["comonotone"].std() >= totals["copula"].std() >= 0.5 * totals["independent"].std()
    assert totals["comonotone"].std() > totals["independent"].std()


def test_national_rosters_keys_and_history_sum_the_complete_trusts():
    import pandas as pd

    days = pd.to_datetime(["2025-06-01", "2025-06-01", "2025-06-06"])
    joint = pd.DataFrame({"group": ["B", "A", "A"], "day": days})
    rosters = national_rosters(joint)
    assert rosters.tolist() == [("A", "B"), ("A",)]
    sites = pd.DataFrame(
        {
            "group": ["A", "A", "B", "A", "A"],
            "day": pd.to_datetime(
                ["2025-06-01", "2025-06-01", "2025-06-01", "2025-06-06", "2025-06-06"]
            ),
            "j": [0, 1, 2, 0, 1],
            "first": [100, 100, 100, 340, 340],
            "last": [84, 84, 84, 324, 324],
            "n": [48] * 5,
        }
    )
    keys = national_keys(sites, rosters)
    assert keys["first"].tolist() == [100, 340] and keys.j.tolist() == [0, 1]
    hist = np.arange(400 * 3, dtype=float).reshape(400, 3)
    history = national_history(sites, {"hist": hist}, rosters)
    np.testing.assert_allclose(history[:, 0], hist.sum(axis=1))
    np.testing.assert_allclose(history[:, 1], hist[:, :2].sum(axis=1))
    bad = sites.copy()
    bad.loc[2, "first"] = 101
    with pytest.raises(ValueError):
        national_keys(bad, rosters)


def test_interval_sides_split_the_misses_of_the_ensemble_interval():
    draws = np.arange(1, 101, dtype=float)[:, None] * np.ones((1, 4))
    observed = np.array([0.5, 50.0, 95.5, 10.0])
    below, above = interval_sides(draws, observed)
    # the 80% interval runs from the 10th to the 90th of 100 members
    assert below == pytest.approx(0.25) and above == pytest.approx(0.25)
    stats = ensemble_stats(draws[:, :, None], observed[:, None])
    assert stats["coverage80"][0] == 2
