"""Checks on samples, including comparison against GluonTS test generation."""

import numpy as np
import pandas as pd
import pyarrow as pa
from gluonts.dataset.split import split
from sample import OUT, draw, tasks


def test_all_tasks():
    manifest = pd.read_csv(OUT / "index.csv")
    data = tasks()
    assert manifest.task.tolist() == data.task.tolist()
    assert manifest.path.tolist() == data.path.tolist()
    assert len(manifest) == 97 and manifest.path.nunique() == 55
    assert manifest.n.sum() == 5139 and manifest.valid_targets.sum() == 1417353
    assert manifest.candidates.sum() == 371330
    assert (manifest.n == 64).sum() == 71
    assert manifest.rejected.sum() == 33
    for z in manifest.itertuples():
        assert z.id == z.Index
        assert z.n == min(64, z.candidates)
        assert z.candidates == z.windows * z.dimensions * z.rows
        assert z.windows == (
            1
            if z.dataset == "m4"
            else min(20, (z.min_length + 10 * z.horizon - 1) // (10 * z.horizon))
        )
        with np.load(OUT / f"{z.id:03d}.npz") as t:
            x, y = t["x"], t["y"]
            assert x.shape == (z.n, 512) and y.shape == (z.n, z.horizon)
            assert x.dtype == y.dtype == np.dtype(np.float32)
            assert np.isfinite(y).sum() == z.valid_targets and np.isfinite(y).any(1).all()
            assert np.isfinite(x).any(1).all()
            np.testing.assert_array_equal(
                np.isfinite(x), np.arange(512)[None, :] >= 512 - t["end"][:, None]
            )
            idx = t["row"], t["column"], t["window"]
            assert len(set(zip(*idx, strict=True))) == z.n
            for ids, limit in zip(idx, [z.rows, z.dimensions, z.windows], strict=True):
                assert ids.min() >= 0 and ids.max() < limit
            assert np.min(t["end"] + (z.windows - t["window"]) * z.horizon) >= z.min_length


def test_split_against_gluonts():
    """Known varying lengths, horizon/stride, independent coordinates and missing values."""
    for h, w in ((720, 3), (6, 1), (48, 20), (8, 3), (900, 1)):
        raw = [
            np.stack([np.arange(i + 1, i + 1 + h * w + k) + 10000 * j for j in range(3)]).astype(
                "f"
            )
            for i, k in enumerate([20, 591])
        ]
        for row in raw:
            row[0, :3] = np.nan
            row[2, 4:7] = np.nan
        tbl = pa.table({"target": pa.array([r.tolist() for r in raw])})
        data, total, skipped = draw(tbl, h, w, 123, 3)
        assert skipped == 0 and total == 6 * w
        for row, r in enumerate(raw):
            _, test = split(
                [dict(target=r, start=pd.Period("2000-01-01", freq="h"))], offset=-w * h
            )
            instances = list(test.generate_instances(prediction_length=h, windows=w, distance=h))
            for i in np.flatnonzero(data["row"] == row):
                col = data["column"][i]
                hist, truth = instances[data["window"][i]]
                x = pd.Series(hist["target"][col, -512:]).ffill().fillna(0.0).to_numpy()
                np.testing.assert_array_equal(data["x"][i, -len(x) :], x)
                np.testing.assert_array_equal(data["y"][i], truth["target"][col])


def test_no_future_imputation():
    a = pa.table(
        {
            "target": [
                [None, 1.0, None, 2.0, None, 4.0, 5.0],
                [None, None, None, None, None, 7.0, 8.0],
                [1.0, 2.0, 3.0, 4.0, 5.0, None, None],
            ]
        }
    )
    d, n, bad = draw(a, 2, 1, 7, 1)
    assert n == 3 and bad == 2 and len(d["x"]) == 1
    np.testing.assert_array_equal(d["x"][0, -5:], [0.0, 1.0, 1.0, 2.0, 2.0])
    np.testing.assert_array_equal(d["y"][0], [4.0, 5.0])
