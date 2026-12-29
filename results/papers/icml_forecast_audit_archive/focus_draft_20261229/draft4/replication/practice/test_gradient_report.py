"""Checks of the optimism predicted from gradients on cases with a known answer."""

import gradient_report as G
import numpy as np


def test_constant_products_add_up_over_passes():
    dots = np.zeros((6, 5, 2, 2))
    dots[:, :, 0, 1], dots[:, :, 1, 1] = 4.0, 1.0
    r = G.predicted(dots, np.full((6, 5), 0.5 / G.BATCH), 1)
    for k, e in enumerate((1, 2, 4, 8, 16)):
        np.testing.assert_allclose(r[k], G.RATE / G.BATCH * 0.5 * e * np.array([4.0, 1.0]))


def test_products_are_interpolated_between_passes():
    dots = np.zeros((6, 1, 2, 2))
    dots[:, 0, 0, 0] = [0, 1, 2, 4, 8, 16]  # value equal to the number of passes made
    r = G.predicted(dots, np.ones((6, 1)), 0)[:, 0] / G.RATE
    np.testing.assert_allclose(r, [sum(range(e)) for e in (1, 2, 4, 8, 16)])


def test_gap_of_known_losses():
    inside = np.array([[2.0, 2.2]])
    np.testing.assert_allclose(G.gap(inside, inside * 0.3), 0, atol=1e-12)  # equal relative optimism cancels
    # held out: 2.5 and 2.2, so a benefit of 12% against -10% in-sample
    np.testing.assert_allclose(G.gap(inside, np.array([[0.5, 0.0]])), 22.0)


def test_a_clipped_outlier_keeps_its_own_weight():
    dots = np.zeros((6, 2, 2, 2))
    dots[:, 0, 0, 1], dots[:, 1, 0, 1] = 100.0, 1.0  # one target with a gradient product 100 times as large
    own = np.tile([0.01, 1.0], (6, 1))
    r = G.predicted(dots, own, 1)[0, 0] / G.RATE
    np.testing.assert_allclose(r, 1.0)
    np.testing.assert_allclose(G.predicted(dots, np.full((6, 2), own.mean()), 1)[0, 0] / G.RATE, 0.505 * 50.5)
