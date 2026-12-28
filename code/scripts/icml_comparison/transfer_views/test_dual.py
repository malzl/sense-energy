"""Deterministic checks of the training designs on artificial records."""

import numpy as np
import torch
from dual import batches, change
from dual_stats import summarise
from target_counts import origins, windowbank
from transfer import order, split


def paired():
    x = np.arange(4 * 399, dtype="f").reshape(4, 399)
    for v in ("observed", "copied", "missing"):
        y = change(x, v)
        np.testing.assert_array_equal(x[:, :336], y[:, :336])
        np.testing.assert_array_equal(x[:, 351:], y[:, 351:])
        if v == "copied":
            np.testing.assert_array_equal(y[:, 336:351], x[:, :15])
        if v == "missing":
            assert np.isnan(y[:, 336:351]).all()
    for n in (1986, 2400):
        for r in range(4):
            for i in range(5):
                a, _, _, s = split(n, r, i)
                idx, pos = batches(a.sum(), s)
                np.testing.assert_array_equal(idx[::2], idx[1::2])
                assert np.all(pos[::2] == 336) and np.all(pos[1::2] == 351)
                for k in range(1, 11):
                    counts = np.bincount(idx[: 3200 * k : 2], minlength=a.sum())
                    assert np.ptp(counts) <= 1 and counts.min() > 0


def windows():
    x = torch.arange(250 * 399, dtype=torch.float32).reshape(-1, 399)
    a = np.ones(len(x), bool)
    ids = order(a, 6154, 64)
    pos = origins(ids, 7097, "windows")
    assert set(pos[ids >= 0]) == set(range(337))
    first = windowbank(x, ids, pos, False)
    second = windowbank(x, ids, pos, True)
    y1, y2 = [v[:, :, 351:].nan_to_num(nan=-1).flatten(1).sort(1).values for v in (first, second)]
    assert torch.equal(y1, y2)
    torch.testing.assert_close(first[:, :128, :351], second[:, :128, :351], equal_nan=True)
    for i, j in zip(*np.where((ids >= 0) & (pos >= 289)), strict=True):
        target = x[ids[i, j]]
        slot = 128 + np.count_nonzero((ids[i, :j] >= 0) & (pos[i, :j] >= 289))
        row = second[i, slot]
        assert torch.equal(row[15:351], target[:336])
        assert torch.equal(row[366:][row[366:].isfinite()], target[351 : pos[i, j] + 63])
    hit = np.arange(337)[:, None] + 62 >= 351 + np.arange(48)
    np.testing.assert_equal(hit.sum(0), np.arange(48, 0, -1))


def linear():
    torch.manual_seed(9003)
    w = torch.randn(64, 5, dtype=torch.float64, requires_grad=True)
    z = torch.tensor([1.0, 2.0, 3.0, 1.0, 1.0], dtype=w.dtype)
    u = torch.tensor([0.0, 1.0, 3.0, 4.0, 1.0], dtype=w.dtype)
    for h, k in [(48, 15), (16, 16), (16, 1), (48, 0)]:
        a = w @ z
        b = w @ u
        target = torch.arange(h, dtype=w.dtype)
        train = ((a[k : k + h] - target) ** 2).mean()
        test = (b[:h] - target).abs().mean()
        g, t = torch.autograd.grad(train, (w, a))
        j, p = torch.autograd.grad(test, (w, b))
        dot = (g * j).sum()
        torch.testing.assert_close(dot, (z @ u) * (t @ p))
        assert torch.count_nonzero(t * p) == max(0, h - k)
        assert bool(dot == 0) == (k >= h)


def rule():
    x = np.random.default_rng(16).uniform(3, 10, (4004, 4))
    z = summarise(x)
    np.testing.assert_allclose(z["held"] - z["train"], z["gap_pp"], atol=1e-12)


if __name__ == "__main__":
    paired()
    windows()
    linear()
    rule()
    print(
        "Both configurations seen equally, exact crop labels, linear identity and reversal rule verified."
    )
