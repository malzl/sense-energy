"""Reconcile one-step forecasts for groups of series from public fev-bench data.

The evaluation date is the first step of each official ERCOT daily, Favorita daily
or hierarchical sales weekly window. Each group consists of its series and their sum.
We predict the sum separately from its own history. Each origin has 32 previous
one-step forecasts with observed outcomes, in chronological order.

Run with the project Python to check the identities and dates against the cached
benchmark windows where available. No network access or new data files are needed.
"""

import os
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

REVISION = "d3e7e720f4158eab03ebcb021f1cce779cd92acc"
HUB = Path(os.environ.get("HF_HUB_CACHE", Path.home() / ".cache/huggingface/hub"))
SOURCE = HUB / "datasets--autogluon--fev_datasets" / "snapshots" / REVISION
WINDOWS = Path(__file__).resolve().parents[4] / "results/experiments/icml_scout/public/data"
HISTORY = 32
TRAIN = 256


def _read(dataset, frequency, horizon, n_windows, target="target"):
    """Return IDs, aligned observations [dates, series], and evaluation dates."""
    data = pq.read_table(SOURCE / dataset / frequency, columns=["id", "timestamp", target])
    ids = np.asarray(data["id"].to_pylist())
    assert len(np.unique(ids)) == len(ids)
    timestamps = np.asarray(data["timestamp"].to_pylist(), dtype="datetime64[D]")
    assert (timestamps == timestamps[:1]).all()
    assert (np.diff(timestamps[0]) == np.timedelta64(7 if frequency == "1W" else 1, "D")).all()
    values = np.asarray(data[target].to_pylist(), dtype=np.float64).T
    assert np.isfinite(values).all() and (values >= 0).all()
    starts = len(values) - horizon * np.arange(n_windows, 0, -1)
    # fev iterates non-overlapping windows and sorts string identifiers within each.
    # Only use the cached outcomes for this date and alignment check.
    cached = WINDOWS / f"{dataset}_{frequency}.npz"
    if cached.exists():
        with np.load(cached) as cache:
            assert int(cache["horizon"]) == horizon
            expected = values[starts[0] :, np.argsort(ids)].reshape(n_windows, horizon, len(ids))
            np.testing.assert_array_equal(
                cache["window"], np.repeat(np.arange(n_windows), len(ids))
            )
            np.testing.assert_allclose(cache["y"], expected.swapaxes(1, 2).reshape(-1, horizon))
    if dataset == "favorita_transactions":
        # 10 consecutive 28-day windows ending on 15 August 2017, inclusive.
        assert timestamps[0, starts[0]] == np.datetime64("2016-11-09")
        assert timestamps[0, -1] == np.datetime64("2017-08-15")
    return ids, values, starts


def _predict(past, season):
    """Fit a separate autoregression at every node using only completed outcomes."""
    lags = np.array([1, 2, season])
    times = np.arange(max(season, len(past) - TRAIN), len(past))
    assert len(times) >= 3
    # Axes are node, date and lag. Each regression has a separate intercept.
    x = past[times[:, None] - lags].transpose(2, 0, 1)
    y = past[times].T
    mx = x.mean(axis=1)
    my = y.mean(axis=1)
    x = x - mx[:, None]
    gram = x.swapaxes(-1, -2) @ x
    rhs = x.swapaxes(-1, -2) @ (y - my[:, None])[..., None]
    # Set the penalty to 10% of the mean diagonal, as in the temporal comparison.
    penalty = 0.1 * np.diagonal(gram, axis1=-2, axis2=-1).mean(axis=-1)
    gram += np.where(penalty > 0, penalty, 1.0)[:, None, None] * np.eye(len(lags))
    coefficients = np.linalg.solve(gram, rhs)[..., 0]
    return my + ((past[-lags].T - mx) * coefficients).sum(axis=1)


def _replay(leaves, starts, season):
    values = np.column_stack((leaves.sum(axis=1), leaves))
    origins = starts[:, None] + np.arange(-HISTORY, 1)
    truth = values[origins]
    # Overlapping archives share a forecast only at exactly the same origin.
    forecasts = {i: _predict(values[:i], season) for i in np.unique(origins)}
    base = np.stack([np.stack([forecasts[i] for i in row]) for row in origins])
    scale = np.stack([np.abs(values[:i]).mean(axis=0) for i in origins[:, 0]])
    # One Favorita store has no transactions yet in several early windows.
    # Use the mean level per store for an unseen store, from the same prefix.
    fallback = np.maximum(1.0, scale[:, 1:].mean(axis=1, keepdims=True))
    scale = np.where(scale > 0, scale, fallback)
    assert base.shape == truth.shape == (len(starts), HISTORY + 1, values.shape[1])
    assert np.isfinite(base).all() and np.isfinite(scale).all() and (scale > 0).all()
    np.testing.assert_allclose(truth[..., 0], truth[..., 1:].sum(axis=-1))
    return base, truth, scale


def batches():
    """Yield (task, base [B,33,p], truth [B,33,p], scale [B,p]), total first."""
    ids, values, starts = _read("ercot", "1D", 28, 20)
    assert len(ids) == 8
    yield "ercot_1D", *_replay(values, starts, 7)
    ids, values, starts = _read("hierarchical_sales", "1W", 13, 10)
    # The QTY_B1_*, ..., QTY_B4_* series are individual products. Each group
    # shares the same dates, so the four groups do not give 40 independent weeks.
    for group, n in enumerate((42, 45, 21, 10), start=1):
        selected = np.char.startswith(ids, f"QTY_B{group}_")
        assert selected.sum() == n
        yield f"hierarchical_sales_1W_B{group}", *_replay(values[:, selected], starts, 52)
    ids, values, starts = _read("favorita_transactions", "1D", 28, 10, "transactions")
    assert len(ids) == 51
    yield "favorita_transactions_1D", *_replay(values, starts, 7)


if __name__ == "__main__":
    for task, base, truth, scale in batches():
        discrepancy = (base[:, -1, 0] - base[:, -1, 1:].sum(axis=1)) / scale[:, 0]
        assert np.any(np.abs(discrepancy) > 1e-8)
        print(task, base.shape, "mean absolute scaled discrepancy", np.abs(discrepancy).mean())
