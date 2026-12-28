"""Checks of the bias, its two factors, the line in the share of dates and the size term on cases with a known answer."""

import factors as F
import numpy as np
import pytest
import ridge_shares as RS
import ridge_terms as T
import shares as S
import size_report as Z


def test_bias_is_acquired_times_share_lost():
    # in-sample 6 and 9, held out 10 and 9: optimism 4 and 0
    m = F.measures(np.array([[6.0, 9.0, 10.0, 9.0], [6.0, 8.0, 10.0, 9.0]]))
    np.testing.assert_allclose(m["bias"], [40, 30])
    np.testing.assert_allclose(m["acquired"], 40)
    np.testing.assert_allclose(m["kept"], [0, 25])
    np.testing.assert_allclose(m["bias"], m["acquired"] * (1 - m["kept"] / 100))
    np.testing.assert_allclose(m["train"], [-50, -100 / 3])


def test_in_sample_backtest_favours_the_update_only_above_the_bias():
    rng = np.random.default_rng(3)
    out = rng.uniform(5, 10, (500, 2))
    inn = out - rng.uniform(0, 4, (500, 2))
    m = F.measures(np.c_[inn, out])
    np.testing.assert_array_equal(m["train"] > 0, m["held"] > m["bias"])
    rho = m["acquired"] / 100
    np.testing.assert_allclose(m["train"], (m["held"] - m["bias"]) / (1 - rho))
    np.testing.assert_allclose(m["gap"], (m["bias"] - rho * m["held"]) / (1 - rho))


def test_line_through_the_single_origins():
    straight = -3 + 8 * S.W
    bent = straight.copy()
    bent[3] -= 2  # half of the dates at each origin
    s = S.summary(np.stack([straight, bent]))
    np.testing.assert_allclose(s["distance"], 4)
    np.testing.assert_allclose(s["size"], 1)
    np.testing.assert_allclose(s["off_50"], [0, -2], atol=1e-12)
    np.testing.assert_allclose(s["mean_off"], [0, 0.4], atol=1e-12)
    np.testing.assert_allclose(s["left_70"], 100 * 2.6 / 5)  # (2 * 0.7 - 1) * 4 + 1 of 4 + 1


@pytest.fixture
def made_up():
    rng = np.random.default_rng(5)
    return rng.normal(size=(17, 200, 9)).cumsum(0) / 3 + rng.normal(size=(200, 9)), rng.normal(size=(200, 3))


def test_groups_of_dates_offset_each_other(made_up):
    """Each date keeps its full distance term toward its own origin, so the mean over dates has the factor 2w - 1."""
    a, y = made_up
    for share in RS.SHARES:
        w, first = RS.shared(share, 200)
        assert first.sum() == 2 * share and (w.sum(0) == 1).all()
        g, mean, _ = T.fit(a, w, y, 0.7)
        d, _ = T.terms(a, mean, g, T.EARLY, T.LATE)
        apart = T.square(a[T.EARLY] - a[T.LATE], g)
        np.testing.assert_allclose(d, np.where(first, 1, -1) * apart)
    equal = np.ones(200)  # equal distances: the mean is exactly 2w - 1 of them
    np.testing.assert_allclose((np.where(RS.shared(70, 200)[1], 1, -1) * equal).mean(), 0.4)


def test_shares_are_nested():
    groups = [RS.shared(s, 200)[1] for s in RS.SHARES]
    assert all((a <= b).all() for a, b in zip(groups, groups[1:], strict=False))


def test_size_term_adds_up_over_passes():
    dots = np.zeros((6, 4, 2, 2))
    dots[:, :, 0], dots[:, :, 1] = [6.0, 2.0], [1.0, 3.0]  # means over the trained origins: 4 at the earlier origin, 2 at the later
    f = {"dots": dots, "clip": np.full(6, 0.5), "at": np.array([0, 1, 2, 4, 8, 16])}
    for e in (1, 4, 16):
        np.testing.assert_allclose(Z.predicted(f, e), Z.RATE / Z.BATCH * 0.5 * e * np.array([4.0, 2.0]))


def test_products_are_interpolated_between_the_stages():
    """Products that grow with the pass, 0 to 3, measured only before the passes 0, 1, 2 and 4."""
    at = np.array([0, 1, 2, 4])
    f = {"dots": np.ones((4, 3, 2, 2)) * at[:, None, None, None], "clip": np.ones(4), "at": at}
    np.testing.assert_allclose(Z.by_target(f, 4), np.full((3, 2), (0 + 1 + 2 + 3) * Z.RATE / Z.BATCH))


def test_distance_cancels_in_the_size_term():
    """For a symmetric product, equal training at both origins leaves the difference of the squared lengths."""
    rng = np.random.default_rng(9)
    s, t = rng.normal(size=(2, 30, 6))
    dots = np.stack([[(s * s).sum(1), (s * t).sum(1)], [(t * s).sum(1), (t * t).sum(1)]])  # score x trained x target
    f = {"dots": np.broadcast_to(np.moveaxis(dots, 2, 0), (6, 30, 2, 2)), "clip": np.ones(6), "at": np.array([0, 1, 2, 4, 8, 16])}
    r = Z.predicted(f, 1) * Z.BATCH / Z.RATE
    np.testing.assert_allclose(r[0] - r[1], ((s * s).sum(1) - (t * t).sum(1)).mean() / 2)
