"""Meter-only or count-only PathFM-125M, forecasting an unobserved day and then the target day."""

import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "icml_spans"))
from data import LOCAL, ROOT


def choose_public(domain):
    meta = pd.read_csv(LOCAL / domain / "test/index.csv")
    if domain == "redset":
        return meta
    assert domain == "electricity"
    rng = np.random.default_rng(413)
    out = []
    for _, g in meta.groupby("j", sort=True):
        out.extend(
            rng.choice(part) for part in np.array_split(g.sort_values("day").index.to_numpy(), 20)
        )
    return meta.loc[out].copy()


def context(domain, frame):
    y = np.load(ROOT.parent / "icml_public" / (domain + ".npz"), allow_pickle=False)["y"]
    sites = frame.j.to_numpy()
    idx = frame.day.to_numpy()[:, None] + np.arange(-29, -1)
    assert (idx[:, -1] + 2 == frame.day.to_numpy()).all() and (idx[:, 0] >= 7).all()
    x = y[idx, sites[:, None]].copy()
    print(
        domain,
        "context",
        x.shape,
        "missing",
        np.isnan(x).sum(),
        "affected rows",
        np.isnan(x).any((1, 2)).sum(),
        "dates",
        frame.day.nunique(),
        flush=True,
    )
    if domain == "electricity":
        # The two DST dates per year were excluded from the input panel.
        # Replace missing input intervals with the corresponding reading seven days earlier.
        x = np.where(np.isfinite(x), x, y[idx - 7, sites[:, None]])
    assert np.isfinite(x).all()
    return x.reshape(len(frame), 1, -1).astype("float32")


if __name__ == "__main__":
    from pathfm import PathFMPipeline

    domain = sys.argv[1]
    torch.manual_seed(42)
    root = Path(os.environ["D"])
    fc = PathFMPipeline.from_pretrained(
        str(root / "model"), device="cpu", num_samples=28, local_files_only=True
    )
    frame = choose_public(domain)
    x = context(domain, frame)
    t0 = time.monotonic()
    work = root / domain
    work.mkdir(exist_ok=True, mode=0o700)
    for k in range(0, len(frame), 20):
        end = min(len(frame), k + 20)
        fn = work / f"batch{k:04d}.npy"
        if fn.exists():
            continue
        fc.set_stream(k)
        inputs = torch.from_numpy(x[k:end])
        samples = fc.predict_samples(inputs, prediction_length=96)
        paths = torch.stack(samples)[:, 0, :, 48:].cpu().numpy()
        assert paths.shape == (end - k, 28, 48) and np.isfinite(paths).all()
        np.save(fn, paths)
        if k % 100 == 0:
            print(domain, "completed", end, "seconds", round(time.monotonic() - t0, 2), flush=True)
    print(domain, "finished", len(frame), "seconds", round(time.monotonic() - t0, 2), flush=True)
