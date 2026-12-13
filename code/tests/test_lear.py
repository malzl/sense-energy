"""LEAR benchmark: exact agreement with scikit-learn and issue-time inputs."""

import sys
import warnings
from pathlib import Path

import numpy as np
import pytest
from sklearn.linear_model import LassoLarsIC

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts/hospital_forecast"))
import lear  # noqa: E402


def _window(n, rng):
    """Collinear daily inputs like LEAR's lags, with weekday dummies and a holiday flag."""
    days = np.arange(n)
    base = rng.standard_normal((n, 6)).cumsum(axis=0)
    lags = base @ rng.standard_normal((6, lear.N_CONT)) + 0.2 * rng.standard_normal(
        (n, lear.N_CONT)
    )
    lags = 50 + np.abs(lags)
    dummies = np.eye(7)[days % 7]
    holiday = (days % 29 == 3).astype(float)[:, None]
    x = np.concatenate([lags, dummies, holiday], axis=1)
    y = 40 + lags[:, :48] * 0.6 + 5 * dummies[:, [5]] + rng.standard_normal((n, 48))
    return x, y


@pytest.mark.parametrize("n", [56, 84, 364])
def test_fit_matches_lassolarsic(n):
    rng = np.random.default_rng(n)
    x, y = _window(n + 1, rng)
    y[:-1][rng.random(y[:-1].shape) < 0.02] = np.nan  # some half-hours lose a few target days
    pred, chosen, status, checks = lear.fit_window(x[:-1], y[:-1], x[-1], tuple(range(48)))
    checks = np.array(checks)
    assert len(checks) == 48 and np.isfinite(pred).all()
    assert checks[:, 0].max() < 1e-8
    np.testing.assert_array_equal(checks[:, 1], checks[:, 2])
    assert set(np.unique(status)) <= {0, 1}


def test_prediction_is_back_transformed_lassolarsic():
    rng = np.random.default_rng(7)
    x, y = _window(200, rng)
    pred, _, _, _ = lear.fit_window(x[:-1], y[:-1], x[-1])
    med, scale = lear.robust(x[:-1, : lear.N_CONT])
    keep = scale > 1e-9
    d = x[:-1, lear.N_CONT :]
    kd = d.std(axis=0) > 0
    z = np.concatenate(
        [np.arcsinh((x[:-1, : lear.N_CONT][:, keep] - med[keep]) / scale[keep]), d[:, kd]], 1
    )
    z0 = np.r_[
        np.arcsinh((x[-1, : lear.N_CONT][keep] - med[keep]) / scale[keep]), x[-1, lear.N_CONT :][kd]
    ]
    for h in (0, 30):
        ym, ys = lear.robust(y[:-1, h : h + 1])
        zy = np.arcsinh((y[:-1, h] - ym[0]) / ys[0])
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            ref = LassoLarsIC(criterion="aic", noise_variance=np.var(zy), max_iter=2500)
            ref.fit(z, zy)
        expected = ym[0] + ys[0] * np.sinh(ref.predict(z0[None])[0])
        assert pred[h] == pytest.approx(expected, rel=1e-9)


@pytest.mark.parametrize("lead", [1, 2, 3, 7, 14])
def test_inputs_end_at_the_issue(lead):
    days = 60
    stamp = np.arange(days)[:, None] * 48 + np.arange(48)[None, :]  # half-hours since day 0
    m = dict(
        hist=stamp[:, :, None].astype(float),
        weekday=np.arange(days) % 7,
        holiday=np.zeros(days),
    )
    target = 40
    x = lear.design(m, 0, [target], lead)[0]
    issue_cut = (target - lead) * 48 + lear.ISSUE_SLOT  # the reading of 16:00 to 16:30
    lags = x[: lear.N_CONT]
    assert lags.max() == issue_cut
    week = target - 7 * (lead // 7 + 1)
    assert (week - target) % 7 == 0 and week < target - lead
    np.testing.assert_array_equal(lags[-48:], stamp[week])
    np.testing.assert_array_equal(x[lear.N_CONT : lear.N_CONT + 7], np.eye(7)[target % 7])
