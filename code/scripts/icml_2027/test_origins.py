"""Verify target membership, history and scoring for the origin comparisons."""

from types import SimpleNamespace

import numpy as np
import torch
from crops import schedule
from origins import diagnose, expand, score, summarize


def test_diagnostics_retains_the_case_dimension():
    v = np.ones((35, 4, 4, 4))
    v[:, 1, 0, 0] = 0.5
    v[:, 3, -1, 0] = 0.5
    prior = np.ones((35, 4, 4))
    assert (diagnose(prior, v).auc == 1).all()
    sites = np.repeat(np.arange(5), 7)
    days = 28 * np.tile(np.arange(7), 5)
    out = summarize(days, sites, sites, prior, v, [0, 1, 7, 15])
    assert out.loc[out.metric == "interaction", "avg"].item() == 0.5


def test_mask():
    a = torch.arange(399, dtype=torch.float32)[None].repeat(3, 1)
    for k in range(16):
        v = expand(a, k)
        obs = v[:, :351]
        lab = v[:, 351:]
        assert torch.isnan(obs[:, : 15 - k]).all()
        assert torch.equal(obs[:, 15 - k :], a[:, : 336 + k])
        assert torch.equal(lab[:, 15 - k : 63 - k], a[:, -48:])
        assert torch.isfinite(lab).sum().item() == 3 * 48
        assert torch.isfinite(obs).sum().item() == 3 * (336 + k)
        assert torch.nan_to_num(obs).max() < 351
        altered = a.clone()
        altered[:, -48:] = 1150
        torch.testing.assert_close(expand(altered, k)[:, :351], obs, equal_nan=True)


def test_realign():
    class Trend:
        def eval(self):
            pass

        def __call__(self, context):
            point = context[:, -1, None, None] + torch.arange(1, 65)[None, None, :]
            return SimpleNamespace(quantile_preds=point.repeat(1, 9, 1))

    v = torch.arange(399, dtype=torch.float32)[None].repeat(6, 1)
    s = score(Trend(), v, np.ones(6), range(16))
    np.testing.assert_allclose(s[:, :, :2], 0, atol=1.0e-12)
    np.testing.assert_allclose(s[:, :, 2], 1)
    np.testing.assert_allclose(s[:, :, 3], 0)


def test_jitter_schedule():
    p = schedule(530, 103)
    assert np.all(p[:, :, 0] == 0)
    assert np.all(p[:, :, 1] == p[0, :, 1])
    assert np.all(np.sort(p[:, :, 2], axis=0) == np.arange(16)[:, None])
    assert np.array_equal(p, schedule(530, 103))
