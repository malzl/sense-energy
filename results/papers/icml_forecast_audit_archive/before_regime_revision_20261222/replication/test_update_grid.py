"""Data-free checks on the target, score, fold rotation and validation rule."""

import contextlib

import grid_summary as summary
import numpy as np
import pytest
import torch
import update_grid as grid
from common import assignment


def design():
    bit = np.random.default_rng(42).integers(2, size=100)
    folds, a = assignment(bit, 70)
    b = {k: assignment(bit, k)[1].ravel() for k in (10, 30, 50, 90)}
    return folds, a.ravel(), b


def test_folds_and_origin_schedules():
    folds, a, b = design()
    masks = np.array([grid.masks(folds, i) for i in range(5)])
    np.testing.assert_array_equal(masks.sum(1), np.ones((5, 200)))
    np.testing.assert_array_equal(masks.sum(0), np.repeat([[3], [1], [1]], 200, axis=1))
    np.testing.assert_array_equal(masks[:, :, ::2], masks[:, :, 1::2])
    for i in range(5):
        plan, ids = grid.training_plan(folds, i, a, b)
        assert set(plan) == set(grid.SCHEDULES)
        assert ids.shape == (16, 120)
        assert (np.sort(ids, axis=1) == np.flatnonzero(masks[i, 0])).all()
        for name, f in zip(
            ("late", "mix10", "mix30", "balanced", "mix70", "mix90", "early"),
            (0, 0.1, 0.3, 0.5, 0.7, 0.9, 1),
            strict=True,
        ):
            z = plan[name]
            assert ((z == 336) | (z == 351)).all()
            assert np.allclose((z == 336).mean(1), f)
            assert np.all(np.take_along_axis(z, np.argsort(ids, axis=1), axis=1).std(0) == 0)
        np.testing.assert_array_equal(plan["varied"] <= 343, a[ids])
        assert (plan["sampled"] >= 0).all() and (plan["sampled"] <= 336).all()
        np.testing.assert_array_equal(plan["early"], plan["all_leads"])


@pytest.mark.parametrize("schedule", grid.SCHEDULES)
def test_information_and_forecast_lead(schedule):
    origins = {
        "early": [336, 336],
        "all_leads": [336, 336],
        "late": [351, 351],
        "sampled": [0, 336],
        "varied": [343, 344],
    }.get(schedule, [336, 351])
    raw = torch.arange(798, dtype=torch.float32).reshape(2, 399)
    z = grid.make_train(raw, torch.tensor([origins]), torch.tensor([[0, 1]]), schedule)[0]
    for i, pos in enumerate(origins):
        history = z[i, :351]
        assert history[: 351 - pos].isnan().all()
        assert torch.equal(history[351 - pos :], raw[i, :pos])
        y = z[i, 351:]
        forecast = pos if schedule in ("sampled", "all_leads") else 351
        count = 63 if schedule in ("sampled", "all_leads") else 48
        assert torch.equal(y[y.isfinite()], raw[i, forecast : forecast + count])
        assert y[: forecast - pos].isnan().all()
        assert y[forecast + count - pos :].isnan().all()


def test_score_from_pairwise_distances(monkeypatch):
    x = torch.randn(4, 399, generator=torch.Generator().manual_seed(74))
    q = torch.randn(8, 9, 64, generator=torch.Generator().manual_seed(36))

    def model(_, name, hist):
        assert hist[:4, :15].isnan().all()
        assert torch.equal(hist[:4, 15:], x[:, :336])
        assert torch.equal(hist[4:], x[:, :351])
        return q

    w = torch.tensor([0.15] + [0.1] * 7 + [0.15])
    monkeypatch.setattr(grid, "WEIGHTS", w, raising=False)
    monkeypatch.setattr(grid, "predict", model)
    monkeypatch.setattr(torch, "autocast", lambda *args, **kw: contextlib.nullcontext())
    pred = torch.stack([q[:4, :, 15:63], q[4:, :, :48]], dim=1).transpose(-1, -2)
    truth = x[:, None, -48:]
    point_loss = (pred[..., 0] - truth).abs().mean(-1)
    # The paper assigns the larger tail masses to the outer order statistics.
    pred = pred.sort(dim=-1).values
    diff = (pred - truth.unsqueeze(-1)).abs()
    spread = (pred.unsqueeze(-1) - pred.unsqueeze(-2)).abs()
    direct = ((diff * w).sum(-1) - 0.5 * (spread * w * w[:, None]).sum((-2, -1))).mean(-1)
    torch.testing.assert_close(grid.score(None, "bolt_tiny", x), direct, rtol=1e-5, atol=2e-6)
    torch.testing.assert_close(grid.score(None, "ttm", x), point_loss)


def test_validation_never_uses_held_records():
    v = np.array([True, False])
    cr = np.array(
        [[[[0.25, 0.25], [27, 27]], [[2, 1], [9, 9]]], [[[0.25, 0.25], [27, 27]], [[1, 1], [4, 4]]]]
    )
    assert summary.validation(cr, v, "c2", (0, 0)) == 0.25
    assert summary.validation(cr, v, "linear", (1, 1)) == 1
    cr[:, :, 1] = 1.0e8
    assert summary.validation(cr, v, "linear", (1, 1)) == 1
    with pytest.raises(AssertionError):
        summary.validation(cr, v, "linear", (0, 0))
    with pytest.raises(AssertionError):
        summary.validation(cr, v, "c2", (1, 1))


def test_pool_before_calculating_percentages():
    mask = np.array([[True, False], [False, True]])
    losses = np.array([[[10.0, 11.0], [99.0, 99.0]], [[99.0, 99.0], [3.0, 1.0]]])
    x = summary.pooling(losses, mask, 1)
    np.testing.assert_array_equal(x, [[10.0, 11.0], [3.0, 1.0]])
    assert np.isclose(summary.pct(x.mean(0)), 100 / 13)
    assert not np.isclose(summary.pct(x.mean(0)), summary.pct(x).mean())
    with pytest.raises(AssertionError):
        summary.pooling(losses, mask, 2)
