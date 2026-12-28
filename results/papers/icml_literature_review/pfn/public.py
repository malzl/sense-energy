"""Temporal reconciliation using local fev-bench contexts, without any model downloads.

Each item and evaluation window defines a separate problem. We forecast the first
h = min(8, horizon) values and, independently, their sum. For each of 32 previous
origins and the test origin, we refit two ridge regressions on up to 256 completed
training blocks. The predictors are two previous observations at native resolution
or the two preceding nonoverlapping sums, respectively. Training blocks advance
by one native step. The 32 earlier verification blocks overlap one another and end
before the test period. No errors from other test items enter these fits.

This is a custom experiment on benchmark windows, not the full fev-bench protocol.
Run with the project Python. Only NumPy and the cached data are needed.
"""

from pathlib import Path
from zlib import crc32

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

DATA = Path(__file__).resolve().parents[4] / "results/experiments/icml_scout/public/data"
HISTORY = 32
TRAIN = 256
MIN_TRAIN = 5


def _ridge(x, y, now, valid, end):
    """Direct multi-output ridge with an intercept and a scale-invariant penalty."""

    # Each window closes at a training target strictly before this issue time.
    def select(a):
        return sliding_window_view(a, TRAIN, axis=1)[:, end].swapaxes(-2, -1)

    w = select(valid[..., None])
    n = w.sum(axis=2)
    assert n.min() >= MIN_TRAIN
    design, target = select(x), select(y)
    mx = (design * w).sum(axis=2) / n
    my = (target * w).sum(axis=2) / n
    centred = (design - mx[:, :, None]) * w
    gram = centred.swapaxes(-1, -2) @ centred
    cross = centred.swapaxes(-1, -2) @ (target - my[:, :, None])
    # Penalty equals 10% of the mean diagonal. Constant inputs give the mean.
    penalty = np.trace(gram, axis1=-2, axis2=-1) * 0.05
    gram += np.where(penalty > 0, penalty, 1)[..., None, None] * np.eye(2)
    coefficients = np.linalg.solve(gram, cross)
    return my + ((now - mx)[..., None, :] @ coefficients).squeeze(-2)


def _replay(past, future):
    h = future.shape[-1]
    # The first archive outcome starts t = 31 + h observations before the test.
    offset = HISTORY - 1 + h
    end = np.r_[np.arange(HISTORY), offset]
    prefix_len = TRAIN - 1 + 3 * h
    assert past.shape[1] == prefix_len + offset
    ok = np.isfinite(past)
    prefix = past[:, :prefix_len]
    level = np.nanmean(np.abs(prefix), axis=-1, keepdims=True)
    scale = level * np.r_[h, np.ones(h)]
    clean = np.where(ok, past, 0)
    # Window [two lagged blocks, target] at every available training origin.
    blocks = sliding_window_view(clean, 3 * h, axis=1)
    valid = sliding_window_view(ok, 3 * h, axis=1).all(axis=-1)
    x = blocks[..., : 2 * h]
    y = blocks[..., 2 * h :]
    now = sliding_window_view(clean, 2 * h, axis=1)[:, prefix_len + end - 2 * h]

    def sums(v):
        return v.reshape(*v.shape[:-1], 2, h).sum(axis=-1)

    steps = _ridge(x[..., -2:], y, now[..., -2:], valid, end)
    total = _ridge(sums(x), y.sum(axis=-1, keepdims=True), sums(now), valid, end)
    base = np.concatenate((total, steps), axis=-1)
    earlier = sliding_window_view(past[:, -offset:], h, axis=1)
    actual = np.concatenate((earlier, future[:, None]), axis=1)
    truth = np.concatenate((actual.sum(axis=-1, keepdims=True), actual), axis=-1)
    return base, truth, scale


def batches(limit=128):
    """Yield the task name, forecasts and outcomes [B,33,1+h], and scales [B,1+h].

    Index zero on the last axis is the total. The last row along axis one is the
    evaluation origin. The scale per step is mean absolute demand strictly before
    the first archive target, with h times that value for the parent.
    """
    files = sorted(DATA.glob("*.npz"))
    if not files:
        raise FileNotFoundError(DATA)
    for path in files:
        with np.load(path) as data:
            h = min(8, int(data["horizon"]))
            span = HISTORY - 1 + h
            width = span + TRAIN - 1 + 3 * h
            minimum = span + MIN_TRAIN - 1 + 3 * h
            ctx = data["ctx"][:, -width:].copy()
            future = data["y"][:, :h]
        if ctx.shape[1] < minimum:
            continue
        # Retain only the uninterrupted suffix, excluding all-zero scaling histories.
        continuous = np.logical_and.accumulate(np.isfinite(ctx[:, ::-1]), axis=1)[:, ::-1]
        ctx[~continuous] = np.nan
        eligible = continuous[:, -minimum] & np.isfinite(future).all(axis=1)
        eligible &= np.nansum(np.abs(ctx[:, :-span]), axis=1) > 0
        rows = np.flatnonzero(eligible)
        if not len(rows):
            continue
        if len(rows) > limit:
            rng = np.random.default_rng(crc32(path.stem.encode()))
            rows = np.sort(rng.choice(rows, limit, replace=False))
        past = np.full((len(rows), width), np.nan)
        past[:, -ctx.shape[1] :] = ctx[rows]
        base, truth, scale = _replay(past, future[rows].astype(np.float64))
        assert base.shape == truth.shape == (len(rows), HISTORY + 1, h + 1)
        assert np.isfinite(base).all() and np.isfinite(truth).all()
        assert np.isfinite(scale).all() and (scale > 0).all()
        yield path.stem, base, truth, scale


if __name__ == "__main__":
    counts = []
    for name, f, y, s in batches():
        np.testing.assert_allclose(y[..., 0], y[..., 1:].sum(-1))
        gap = (f[:, -1, 0] - f[:, -1, 1:].sum(-1)) / s[:, 0]
        print(name, len(y), y.shape[2], np.sum(np.abs(gap) > 1e-8), flush=True)
        counts.append(len(y))
    print("Tasks and item-windows", len(counts), sum(counts))
