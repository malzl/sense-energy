"""CPU checks of the extra training schedules against the code behind the saved fits."""

import numpy as np
import pytest
import torch

import arms
import bolt
import weekly
from panels import fit, tr

N = 40


def example(daily):
    rng = np.random.default_rng(3)
    x = torch.as_tensor(rng.normal(size=(N, 70 if daily else 399)), dtype=torch.float32)
    return x, *tr.split(N, 1, 2)[::3]


@pytest.mark.parametrize("daily", [False, True])
@pytest.mark.parametrize("arm", fit.ARMS)
def test_bank_reproduces_the_saved_schedules(daily, arm):
    x, train, seed = example(daily)
    size = arms.shape("cases" if daily else "uci")
    parts = arms.plan(train, seed, arm, *size)
    ours = arms.bank(x, *parts, 351, 64)
    theirs = bolt.batches(x, train, seed, arm, *size[1:])
    torch.testing.assert_close(ours, theirs, rtol=0, atol=0, equal_nan=True)
    # The other two models keep 48 (or 7) readings, the first lead and a weight in 402 columns.
    width, leads, h = (64, 14, 7) if daily else (352, 63, 48)
    ours = arms.bank(x, *parts, width, leads)
    theirs = (weekly.bank if daily else fit.bank)(x, train, seed, arm)
    torch.testing.assert_close(ours[..., :width], theirs[..., :width], rtol=0, atol=0, equal_nan=True)
    used = theirs[..., width + h + 1] == 1
    y = ours[..., width:]
    assert torch.equal(y.isfinite().any(-1), used)
    first = theirs[..., width + h].long()[used]
    assert torch.equal(y[used].isfinite().long().argmax(-1), first)
    assert torch.equal(y[used][y[used].isfinite()].view(-1, h), theirs[..., width : width + h][used])


@pytest.mark.parametrize("daily", [False, True])
def test_new_schedules(daily):
    x, train, seed = example(daily)
    ctx, lag, h = arms.shape("cases" if daily else "uci")
    grid = torch.arange(x.size(1), dtype=torch.float32).expand(N, -1).contiguous()  # value = position
    width = 64 if daily else 352

    ids, pos, off, size = arms.plan(train, seed, "later", ctx, lag, h)
    assert (pos == ctx + lag).all() and (off == 0).all() and size == h
    assert np.array_equal(np.bincount(ids[ids >= 0], minlength=N), 16 * train)

    ids, pos, off, size = arms.plan(train, seed, "windows", ctx, lag, h)
    assert size == lag + h and pos.min() >= size and pos.max() <= ctx
    assert np.array_equal(np.bincount(ids[ids >= 0], minlength=N), 16 * train)
    assert len(np.unique(pos)) > (ctx - size) // 2
    b = arms.bank(grid, ids, pos, off, size, width, size)
    p = torch.as_tensor(pos, dtype=torch.float32)
    assert torch.equal(b[..., width - 1], p - 1)  # last observed reading
    ok = torch.as_tensor(ids >= 0)
    assert torch.equal(b[..., width][ok], p[ok])  # first reading in the loss
    assert torch.equal(b[..., -1][ok], p[ok] + size - 1)
    # No window reaches past the end of the target period.
    assert pos.max() + size <= x.size(1)


def test_masked_loss_equals_the_saved_loss():
    torch.manual_seed(1)
    h = torch.randn(6, 352)
    h[:, :16] = torch.nan
    y = torch.randn(6, 48)
    q = torch.randn(6, 64, 9, requires_grad=True)
    lag = torch.tensor([15, 0, 15, 0, 0, 15])
    weight = torch.tensor([1.0, 1, 1, 1, 1, 0])
    tau = torch.arange(1, 10) / 10
    pick = q.gather(1, (lag[:, None] + torch.arange(48))[..., None].expand(-1, -1, 9))
    sd = (h - torch.nanmean(h, 1, keepdim=True)).square().nanmean(1).sqrt().clamp_min(0.01)
    d = (y[:, :, None] - pick) / sd[:, None, None]
    old = (weight * 2 * torch.maximum(tau * d, (tau - 1) * d).mean((1, 2))).sum() / weight.sum()
    g_old = torch.autograd.grad(old, q)[0]
    wide = torch.full((6, 63), torch.nan)
    for i in range(5):
        wide[i, lag[i] : lag[i] + 48] = y[i]
    new = arms.masked_loss(q[:, :63], h, wide, tau)
    g_new = torch.autograd.grad(new, q)[0]
    torch.testing.assert_close(new, old)
    torch.testing.assert_close(g_new, g_old)
