"""Existing native path archives. All analysis is on CPU, aggregate output only."""

import hashlib
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path("results")
WEEK = Path(os.environ.get("PF_WEEK", "/tmp/native-pf.c5Sgv9VU"))
CLINICAL = Path(os.environ.get("SENSE_WEEK", "/tmp/sense_update.q5cgWmHc"))
NATIVE = ROOT / "experiments/icml_discovery/revision/native"
PUBLIC = ("entsoe_1H", "ercot_1H", "proenfo_gfc12", "proenfo_gfc14", "proenfo_gfc17")
sys.path.insert(0, str((ROOT / "papers/icml_literature_review/pfn_general/calibration").resolve()))
from public_inputs import TEMP, tasks  # noqa: E402


def public():
    for name, family, sel, ctx, y, _ in tasks():
        with np.load(TEMP / f"paths_{name}.npz") as f:
            np.testing.assert_array_equal(f["sel"], sel)
            x = f["forecast"]
        scale = np.nanmean(np.abs(ctx.astype(float)), axis=1)
        assert np.isfinite(scale).all() and (scale > 0).all() and np.isfinite(x).all()
        assert x.shape == (len(y), 64, y.shape[1]) and np.isfinite(y).all()
        yield name, family, x / scale[:, None, None], y / scale[:, None]


def weekly(task, part, model):
    assert task in (*PUBLIC, "sites")
    assert part in ("train", "test")
    src = f"{task}_{part}"
    with np.load(WEEK / f"{src}_contexts.npz") as f:
        ctx, series, block = f["context"], f["series"], f["block"]
    if task == "sites":
        meta = pd.read_csv(CLINICAL / f"chronos_{src}_meta.csv")
        with np.load(CLINICAL / f"chronos_{src}_x.npz") as f:
            h, y = f["h"], f["y"]
        np.testing.assert_array_equal(meta.j, series)
        np.testing.assert_array_equal(meta.b, block)
        assert meta.day.max() <= 894 if part == "train" else meta.day.min() >= 908
    else:
        with np.load(WEEK / "checked" / f"{src}.npz") as f:
            h, y = f["h"], f["y"]
            np.testing.assert_array_equal(f["series"], series)
            np.testing.assert_array_equal(f["block"], block)
        assert block.max() < 0 if part == "train" else block.min() >= 0
    assert y.shape == (len(ctx), 168) and np.isfinite(y).all()
    if model == "PathFM":
        x = np.load(WEEK / f"{src}_pathfm.npy", mmap_mode="r")
        assert x.shape == (len(ctx), 112, 168)
        if task != "sites":
            sig = (
                pd.read_csv(NATIVE / "fingerprints.csv")
                .set_index(["task", "part"])
                .loc[(task, part)]
            )
            for data, ref in ((x, sig.forecast_float32_sha256), (ctx, sig.context_float64_sha256)):
                assert hashlib.sha256(np.ascontiguousarray(data)).hexdigest() == ref
        x = np.maximum(x, 0) / ctx.mean(1)[:, None, None]
    else:
        assert model == "Chronos2-history" and h.shape == (len(ctx), 28, 168)
        x = h
    assert np.isfinite(x).all()
    return x, y, series, block
