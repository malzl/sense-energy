"""Windows of the follow-up in crossed.py. No GPU needed."""

import confirm as C
import crossed as X
import design as D
import numpy as np
import torch


def test_rows_hold_the_history_and_only_the_target_day():
    x = torch.arange(3 * 240, dtype=torch.float32).view(3, 240)  # 216 readings before the day and its 24 hours
    r = X.rows(x, np.array([2, 0, -1]), np.array([8, 0, 8]), 168, 216, 24)
    assert r.shape == (3, 351 + 64)
    assert r[0, :351].isfinite().sum() == 168 and torch.equal(r[0, 351 - 168 : 351], x[2, 216 - 8 - 168 : 216 - 8])
    assert torch.equal(r[1, 351 - 168 : 351], x[0, 48:216])
    assert torch.equal(r[0, 351 + 8 : 351 + 32], x[2, 216:]) and r[0, 351:].isfinite().sum() == 24
    assert torch.equal(r[1, 351 : 351 + 24], x[0, 216:]) and r[1, 351:].isfinite().sum() == 24
    assert r[2, 351:].isnan().all()  # padding never enters the loss


def test_same_windows_as_in_study_b():
    x = torch.randn(4, 399)
    ids, miss = np.array([3, 1, -1, 0]), np.full(4, D.LAG)
    a, b = X.rows(x, ids, miss, D.CTX, D.END, D.H), D.batches(x, ids, miss, "early")
    torch.testing.assert_close(a, b, rtol=0, atol=0, equal_nan=True)


def test_engine_reads_half_hourly_windows(monkeypatch):
    for name in ("CTX", "H", "END", "EARLY"):
        monkeypatch.setattr(C, name, getattr(C, name))  # restored after the test
    X.half_hourly()
    x = torch.arange(2 * 399, dtype=torch.float32).view(2, 399)
    h = C.inputs(x, torch.tensor([15, 0]))
    assert torch.equal(h[0], x[0, :336]) and torch.equal(h[1], x[1, 15:351])


def test_pooled_losses(tmp_path, monkeypatch):
    monkeypatch.setattr(X, "OUT", tmp_path)
    day, g = np.repeat(np.arange(10), 2), np.tile([0, 1], 10)
    fold = day % 5
    for k in range(5):
        test = fold == k
        cr = np.zeros((2, 20, 2), "f")
        cr[1] = np.where(test[:, None], [10, 8], [5, 6])
        cr[0] = [10, 9]
        np.savez(tmp_path / f"s-m-1-0-{k}.npz", cr=cr, train=~test, test=test, n=16, steps=3)
    parts, n, steps = X.pooled("s", "m", 1, 1, g, day)
    assert np.allclose(parts[0][0].mean(0), [10, 9, 5, 6, 10, 9, 10, 8]) and n == [16] * 5 and steps == [3] * 5
    assert X.pooled("s", "m", 1, 2, g, day) is None
