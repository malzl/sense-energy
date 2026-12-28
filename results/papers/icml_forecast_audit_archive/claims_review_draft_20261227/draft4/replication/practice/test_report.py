import design  # noqa: F401  (adds the shared modules to the path)
import numpy as np
import report as R
from comparison_checks import repeat_draws


def test_same_as_published_interval():
    """With equal days in every repetition the draws equal those of the published routine."""
    rng = np.random.default_rng(1)
    g, day = rng.integers(0, 9, 400), rng.integers(0, 200, 400)
    x = rng.gamma(3, size=(4, 400, 5))
    old = repeat_draws(x, g, day, R.RUNS)
    new = R.draws([(v, g, day) for v in x])
    np.testing.assert_allclose(new[0], old[0])
    np.testing.assert_allclose(new[1:5], x.mean(1))
    np.testing.assert_allclose(new[5:], old[1 + R.N :], rtol=1e-9)


def test_gap_from_known_losses():
    k = len(design.VIEWS)
    inn, out = np.full((1, k), 10.0), np.full((1, k), 12.0)
    inn[0, R.LATE], out[0, R.LATE] = 10.5, 9.0
    inn[0, 0] = inn[0, 2] = 11.0
    z = np.repeat(np.concatenate([inn, out], 1), 5 + R.N, 0)
    rows = []
    R.backtests(rows, ["s"], z, 1, 4)
    v = {r[2]: r[3] for r in rows}
    assert np.isclose(v["train"], -5) and np.isclose(v["held"], 25) and np.isclose(v["gap"], 30)
    assert np.isclose(v["kink_in"], 10) and np.isclose(v["kink_out"], 0)  # % of the loss on the same dates
    assert np.isclose(v["R_early"], 2)
