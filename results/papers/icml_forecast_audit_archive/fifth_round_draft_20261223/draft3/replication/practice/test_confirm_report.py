"""Checks the confirmation report on synthetic losses with known answers. No GPU, no study data."""

import confirm as C
import confirm_report as R
import gradient_report as G
import numpy as np
import pytest


def test_kink_marks_only_the_origin_with_a_dip():
    z = np.tile(np.arange(10.0)[None] + 5, (3, 1))
    z[:, 1] -= 1.0  # origin 16:00
    k = R.kink(np.c_[z, np.zeros((3, 9))])
    assert k.shape == (3, 8)
    assert np.allclose(k[:, 0], 100 * 1.0 / z[:, 1])
    assert np.allclose(k[:, 1], 100 * -0.5 / z[:, 1]) and np.allclose(k[:, 2:], 0)


def test_grid_holds_the_origins_of_the_patch_check():
    assert C.GRID[1] == C.EARLY and C.GRID[9] == C.LATE and list(C.GRID[:10]) == list(range(9, -1, -1))
    assert all(m in C.GRID for m in (C.EARLY + 28, C.EARLY + 32, C.EARLY + 36))


def test_backtest_gap_is_held_out_minus_in_sample():
    v = R.backtest(np.array([[8.0, 8.0, 10.0, 9.0]]))
    assert v["train"][0] == 0 and v["held"][0] == pytest.approx(10) and v["gap"][0] == pytest.approx(10)
    assert v["R_early"][0] == 2 and v["R_late"][0] == 1


def test_predicted_optimism_sums_the_passes():
    dots = np.zeros((6, 4, 2, 2))
    dots[:, :, 0, 1], dots[:, :, 1, 1] = 3.0, 1.0
    r = G.predicted(dots, np.full((6, 4), 0.5 / 128), 1)
    want = 1e-5 / 128 * 0.5 * np.array([1, 2, 4, 8, 16])
    assert np.allclose(r[:, 0], 3 * want) and np.allclose(r[:, 1], want)


def test_predicted_gap_uses_in_sample_losses_only():
    inside, r = np.array([[10.0, 10.0]]), np.array([[2.0, 1.0]])
    assert G.gap(inside, r)[0] == pytest.approx(100 * (1 - 11 / 12))
