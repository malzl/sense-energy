"""Synthetic checks of the retrospective design, with no licensed inputs."""

import numpy as np
import pandas as pd
import torch
from dose import splits
from experiments import member_crps, valid
from exposure import SHIFTS, assign, evaluate
from headroom import base
from split import public_digest


def test_controls():
    offsets = {key: set(range(start, start + 63)) for key, start in SHIFTS.items()}
    y = set(range(15, 63))
    assert {key: len(y & v) for key, v in offsets.items()} == {
        "prior": 0,
        "earlier": 0,
        "exact": 48,
        "one": 48,
        "fifteen": 48,
        "patch": 47,
        "context": 0,
    }
    assert set(range(-336, 63)).isdisjoint(range(SHIFTS["prior"] - 336, SHIFTS["prior"] + 63))
    assert y <= set(range(SHIFTS["context"] - 336, SHIFTS["context"]))
    assert max(SHIFTS.values()) + 63 < 28 * 48 + min(SHIFTS.values()) - 336
    g = np.repeat(np.arange(14), np.arange(12, 26))
    side = splits(g, 103)
    assert len(set(side)) == 2
    assert not set(g[side == 0]) & set(g[side == 1])


def test_rotations():
    for k in (4, 7):
        a = assign(595, k, 103)
        assert np.all(np.sort(a, axis=0) == np.arange(k)[:, None])
        assert all(np.ptp(np.bincount(r, minlength=k)) <= 1 for r in a)
        assert not np.array_equal(a, assign(595, k, 226))


def test_scores():
    rng = np.random.default_rng(42)
    a = rng.normal(size=(11, 9, 48))
    y = rng.normal(size=(11, 48))
    d = abs(a - y[:, None]).mean(1) - 0.5 * abs(a[:, :, None] - a[:, None, :]).mean((1, 2))
    np.testing.assert_allclose(member_crps(a, y), d)

    class Mock:
        def eval(self):
            pass

        def __call__(self, context):
            assert context.shape == (11, 336)
            self.quantile_preds = torch.tensor(np.pad(a, ((0, 0), (0, 0), (15, 1))))
            return self

    x = torch.tensor(np.pad(y, ((0, 0), (351, 0))))
    result = evaluate(Mock(), x, np.ones(11))
    w = np.array([0.15] + [0.1] * 7 + [0.15])
    first = abs(a - y[:, None]) * w[None, :, None]
    second = np.einsum("bijk,i,j->bk", abs(a[:, :, None] - a[:, None, :]), w, w)
    np.testing.assert_allclose(result[:, 0], (first.sum(1) - 0.5 * second).mean(1))
    np.testing.assert_allclose(result[:, 0], 0.5 * (result[:, 5] + result[:, 6]))


def test_issue_invariance():
    dates = pd.date_range("2020-01-01", periods=670)
    y = np.random.default_rng(55).uniform(0.5, 1.5, size=(len(dates), 48))
    flag = np.ones(len(dates), bool)
    t = 590
    eligible = valid(y, flag)
    assert eligible[t]
    test, donors, truth, fitted = base(dates, y, flag, dates[450])
    new = y.copy()
    new[t - 1, 33:] = 20
    new[t:] = 50
    _, ii, _, v = base(dates, new, flag, dates[450])
    np.testing.assert_array_equal(fitted[t], v[t])
    np.testing.assert_array_equal(donors[test == t], ii[test == t])
    assert np.all(donors <= test[:, None] - 2)
    assert truth.shape == v.shape
    missing = y.copy()
    missing.reshape(-1)[48 * t - 15 - 48 : 48 * t - 15] = np.nan
    assert not valid(missing, flag)[t]


def test_public_schedule():
    assert public_digest() == "58134a0359766802977a7759855724912c719c878add6f4f65797f04e87a0422"
