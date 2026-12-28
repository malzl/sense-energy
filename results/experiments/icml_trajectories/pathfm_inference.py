"""CPU-only run of the published PathFM-125M sampler. Local files only."""

import os
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "icml_spans"))
from nhs_source import V2, panel
from pathfm import PathFMPipeline
from sample import choose

if __name__ == "__main__":
    torch.manual_seed(42)
    root = Path(os.environ["D"])
    fc = PathFMPipeline.from_pretrained(
        str(root / "model"), device="cpu", num_samples=28, local_files_only=True
    )
    _, _, sub = panel()
    frame = choose(sub)
    with np.load(V2 / "panel.npz") as z:
        hist = z["hist"]
        first = np.argmax(np.isfinite(z["y"]), axis=0)
    steps = np.arange(1344) - 1343
    sites = frame.j.to_numpy()
    idx = frame["last"].to_numpy()[:, None] + steps
    assert (idx[:, -1] + 16 == frame["first"].to_numpy()).all() and (
        idx[:, 0] >= first[sites]
    ).all()
    x = hist[idx, sites[:, None]].copy()
    print(
        "context", x.shape, "missing", np.isnan(x).sum(), "dates", frame.day.nunique(), flush=True
    )
    assert np.isfinite(x).all()
    t0 = time.monotonic()
    work = root / "samples"
    work.mkdir(exist_ok=True, mode=0o700)
    for k in range(0, len(frame), 20):
        end = min(len(frame), k + 20)
        fn = work / f"batch{k:04d}.npy"
        if fn.exists():
            continue
        fc.set_stream(k)
        inputs = torch.from_numpy(x[k:end, None, :])
        samples = fc.predict_samples(inputs, prediction_length=63)
        paths = torch.stack(samples)[:, 0, :, 15:].cpu().numpy()
        assert paths.shape == (end - k, 28, 48) and np.isfinite(paths).all()
        np.save(fn, paths)
        if k % 100 == 0:
            print("completed", end, "seconds", round(time.monotonic() - t0, 2), flush=True)
    print("finished", len(frame), "seconds", round(time.monotonic() - t0, 2), flush=True)
