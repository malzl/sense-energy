"""Generate PathFM-125M forecast trajectories, with no future data as input."""

import argparse
import hashlib
import os
import time
from pathlib import Path

import numpy as np
import torch
from pathfm import PathFMPipeline

TASKS = [
    "proenfo_gfc12",
    "proenfo_gfc14",
    "proenfo_gfc17",
    "ercot_1H",
    "entsoe_1H",
    "neso",
    "europe",
    "ontario",
    "brazil",
    "sites",
    "portugal_original",
    "portugal_additional",
]
BATCH = 16
N = 112


def run(args):
    with open(args.model / "model.safetensors", "rb") as f:
        assert (
            hashlib.file_digest(f, "sha256").hexdigest()
            == "69ad3b4b9ed31677e09b54c5acde2a1fb3e6c2e4021ecd4fd6f36905970c01d2"
        )
    assert (
        hashlib.sha256((args.model / "config.json").read_bytes()).hexdigest()
        == "5ee65deabff04a44ceb93d8d32ddb4dd7c359310921f1a06d1d413e8a2d7088f"
    )
    if args.device == "cuda":
        assert os.environ.get("CUDA_VISIBLE_DEVICES") == "0" and torch.cuda.device_count() == 1
        print("GPU", torch.cuda.get_device_name(0), flush=True)
    torch.manual_seed(42)
    fc = PathFMPipeline.from_pretrained(
        str(args.model), device=args.device, local_files_only=True, num_samples=N, seed=42
    )
    print(fc.sampler_config(), flush=True)
    args.output.mkdir(mode=0o700, parents=True, exist_ok=True)

    def predict(x, seed):
        fc.set_stream(seed)
        with torch.inference_mode():
            raw = fc.predict_samples(
                torch.tensor(x[:, None], dtype=torch.float32),
                prediction_length=168,
                cross_learning=False,
            )
            out = torch.stack(raw)[:, 0, :, :].float().cpu().numpy()
        assert out.shape == (len(x), N, 168) and np.isfinite(out).all()
        return out

    start = time.monotonic()
    for task in args.tasks:
        for label in args.split:
            if task == "portugal_additional" and label == "train":
                continue  # Both Portuguese test groups use the same training panel.
            filename = args.output / f"{task}_{label}_pathfm.npy"
            if filename.exists():
                raise FileExistsError(filename)
            with np.load(args.inputs / f"{task}_{label}_contexts.npz") as src:
                x = src["context"].astype(float)
            norm = x.mean(1)
            assert x.shape == (len(norm), 672) and np.isfinite(x).all() and (norm > 0).all()
            paths = []
            for idx in range(0, len(x), BATCH):
                seed = TASKS.index(task) * 1000000 + 100000 * (label == "train") + idx
                z = x[idx : idx + BATCH]
                y = predict(z, seed)
                if idx == 0:
                    # A second forecast with the same stream and altered neighbouring inputs
                    # must not change any draw for the row under study.
                    changed = z.copy()
                    changed[1:] = changed[1:, ::-1] * 0.1
                    np.testing.assert_array_equal(y[0], predict(changed, seed)[0])
                    np.testing.assert_array_equal(y, predict(z, seed))
                    print(
                        task,
                        label,
                        len(x),
                        "isolation and repeat checks passed",
                        round(time.monotonic() - start, 1),
                        flush=True,
                    )
                paths.append(y)
            out = np.concatenate(paths)
            print(
                task,
                label,
                len(x),
                "negative",
                int((out < 0).sum()),
                "seconds",
                round(time.monotonic() - start, 1),
                flush=True,
            )
            np.save(filename, out)
            if args.device == "cuda":
                print("max GB", torch.cuda.max_memory_allocated() / 1e9, flush=True)


if __name__ == "__main__":
    ps = argparse.ArgumentParser(description=__doc__)
    for key in ["model", "inputs", "output"]:
        ps.add_argument(key, type=Path)
    ps.add_argument("--tasks", nargs="+", choices=TASKS, default=TASKS[:7])
    ps.add_argument("--split", nargs="+", choices=["train", "test"], default=["test", "train"])
    ps.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    run(ps.parse_args())
