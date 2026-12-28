import numpy as np
import pytest
import ridge_terms as T


@pytest.fixture
def made_up():
    rng = np.random.default_rng(7)
    a = rng.normal(size=(17, 40, 12)).cumsum(0) / 3 + rng.normal(size=(40, 12))
    return a, rng.normal(size=(40, 3))


@pytest.mark.parametrize("design", T.DESIGNS)
def test_optimism_is_twice_the_effect_of_an_outcome_on_its_own_forecast(made_up, design):
    """The fit is linear in the outcomes, so raising one of them by one shows the covariance exactly."""
    a, y = made_up
    w = T.weights(design, 40)
    np.testing.assert_allclose(w.sum(0), 1)
    g, mean, b = T.fit(a, w, y, 0.7)
    for i in (0, 1, 2, 3, 17):
        up = y.copy()
        up[i] += 1
        c = T.fit(a, w, up, 0.7)[2]
        for t in (T.EARLY, 9, T.LATE):
            np.testing.assert_allclose(2 * a[t, i] @ (c - b), T.optimism(a, mean, g, t)[i])


@pytest.mark.parametrize("design", T.DESIGNS)
def test_two_terms_add_up(made_up, design):
    a, y = made_up
    g, mean, _ = T.fit(a, T.weights(design, 40), y, 0.7)
    d, z = T.terms(a, mean, g, T.EARLY, T.LATE)
    np.testing.assert_allclose(d + z, T.optimism(a, mean, g, T.EARLY) - T.optimism(a, mean, g, T.LATE), atol=1e-12)


def test_distance_by_design(made_up):
    """Positive for dates trained early, negative for dates trained late, zero for dates trained at both."""
    a, y = made_up
    for design in ("early", "late", "both", "divided"):
        w = T.weights(design, 40)
        g, mean, _ = T.fit(a, w, y, 0.7)
        apart = T.square(a[T.EARLY] - a[T.LATE], g)
        assert (apart > 0).all()
        np.testing.assert_allclose(T.terms(a, mean, g, T.EARLY, T.LATE)[0], (w[T.EARLY] - w[T.LATE]) * apart, atol=1e-12)
    assert w[T.EARLY].sum() == w[T.LATE].sum() == 20 and (w[T.EARLY].reshape(-1, 2).sum(1) == 1).all()


def test_weighted_fit_is_ridge_on_weighted_rows(made_up):
    a, y = made_up
    x = np.concatenate([a[T.EARLY], a[T.LATE]]) * np.sqrt(0.5)
    b = np.linalg.solve(x.T @ x + 0.7 * np.eye(12), x.T @ np.concatenate([y, y]) * np.sqrt(0.5))
    np.testing.assert_allclose(T.fit(a, T.weights("both", 40), y, 0.7)[2], b)
