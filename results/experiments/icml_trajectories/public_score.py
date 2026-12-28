"""Matched public evaluations. Requires CPU PathFM draws and the released public panels."""

import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "icml_spans"))
from data import ROOT, load
from fit import predict
from public_inference import choose_public
from trajectory_metrics import bootstrap, evaluate, mix, nested, ranks, trajectories

OUT = Path(__file__).resolve().parent


def historical_scale(domain, frame, obs):
    raw = np.load(ROOT.parent / "icml_public" / (domain + ".npz"), allow_pickle=False)
    y = raw["y"].astype(float)
    start = 30 if domain == "redset" else pd.DatetimeIndex(raw["dates"]).searchsorted("2013-01-01")
    mu = np.zeros(y.shape[1])
    for j in np.unique(frame.j):
        h = y[: start - 1, j]
        use = np.isfinite(h).all(1) & (h >= 0).all(1)
        mu[j] = h[use].mean()
    scale = mu[frame.j.to_numpy()]
    np.testing.assert_allclose(
        obs, y[frame.day.to_numpy(), frame.j.to_numpy()] / scale[:, None], atol=1.0e-8
    )
    return scale


def run(domain):
    torch.set_num_threads(3)
    torch.set_num_interop_threads(1)
    frame = choose_public(domain)
    idx = frame.index.to_numpy()
    obs = load(domain, "test", "y")[idx]
    hist = load(domain, "test", "daily")[idx]
    alt = load(domain, "test", "alt")[idx]
    x = load(domain, "test", "x")[idx]
    scale = historical_scale(domain, frame, obs)
    root = Path(os.environ["D"]) / domain
    raw = np.concatenate(
        [np.load(root / f"batch{k:04d}.npy") for k in range(0, len(frame), 20)]
    ).astype("float64")
    print(domain, "profiles", raw.shape, "negative", np.sum(raw < 0), "total", raw.size)
    assert raw.shape == (len(frame), 28, 48)
    paths = np.maximum(raw, 0) / scale[:, None, None]
    rank_transfer = np.take_along_axis(np.sort(hist, axis=1), ranks(raw).transpose(0, 2, 1), axis=1)
    np.testing.assert_array_equal(np.sort(rank_transfer, axis=1), np.sort(hist, axis=1))
    e = trajectories(hist)
    other = trajectories(alt)
    pf = trajectories(paths)
    pr = trajectories(rank_transfer)
    methods = dict(
        whole_day=e,
        levels=other,
        levels_half=mix(e, other),
        pathfm=pf,
        pathfm_half=mix(e, pf),
        pathfm_ranks=pr,
        pathfm_ranks_half=mix(e, pr),
    )
    neural = [nested(predict(domain, "nested", seed, 100, x)) for seed in [413, 103, 1709]]
    methods.update(nested=neural[0], nested_half=mix(e, neural[0]))
    out = {k: pd.DataFrame(evaluate(v, obs)) for k, v in methods.items()}
    for mixed in (False, True):
        frames = [pd.DataFrame(evaluate(mix(e, v) if mixed else v, obs)) for v in neural]
        out["nested_three_half" if mixed else "nested_three"] = sum(frames) / 3
    table = bootstrap(frame, out)
    assert np.isfinite(table["mean"]).all()
    table.to_csv(OUT / (domain + ".csv"), index=False)
    print(
        table.query('ref=="whole_day"')
        .pivot(index="method", columns="metric", values="mean")
        .round(6)
        .to_string()
    )


if __name__ == "__main__":
    run(sys.argv[1])
