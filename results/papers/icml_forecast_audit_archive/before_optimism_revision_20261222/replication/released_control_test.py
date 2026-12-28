"""Small CPU checks of the representation controls on artificial panel data."""

import numpy as np

from released_control import interval, windows
from released_kdd import score


def test_window_order_and_missing_readings():
    raw = np.arange(60 * 48, dtype=float)[None, :]
    first = 768 + 47
    raw[0, first - 1] = raw[0, first + 12] = np.nan
    active = np.ones(60, dtype=bool)
    active[28] = False
    data = windows(raw, np.array([0]), active)
    assert data["inputs"][0, -1] == first - 2
    assert data["target"][0, 0] == first
    assert not data["valid"][0, 12] and not data["complete"][0]
    assert data["complete"][-1]
    starts = data["day"] * 48 + 47
    assert np.all(np.diff(starts) >= 96)
    assert ((starts + 95 < 28 * 48) | (starts - 768 >= 29 * 48)).all()
    # Changes after the first origin cannot affect its inputs.
    raw[0, first:] = 1.e6
    changed = windows(raw, np.array([0]), active)
    np.testing.assert_array_equal(changed["inputs"][0], data["inputs"][0])


def test_common_scoring_and_paired_intervals():
    y = np.arange(96, dtype=float)[None, :]
    valid = np.ones_like(y, dtype=bool)
    valid[0, 5] = False
    q = np.tile((y + 3)[..., None], (1, 1, 9))
    for f in (1, 3):
        err = score(np.repeat(q, f, axis=1), y, valid)
        np.testing.assert_allclose(err["crps_sum"], 285)
        np.testing.assert_allclose(err["mae_sum"], 285)
        assert err["count"].item() == 95
    loss = np.arange(1, 21, dtype=float)
    both = np.column_stack((loss, 1.25 * loss))
    groups = np.arange(20) % 4
    np.testing.assert_allclose(interval(groups, np.arange(20) * 2, both, 14), -25.)
