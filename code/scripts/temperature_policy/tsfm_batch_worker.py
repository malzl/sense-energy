"""Multi-job external TSFM batch worker for Timestral-209M and T0-gamma.

Loads the model checkpoint ONCE on the visible CUDA device (strictly GPU 1 via
CUDA_VISIBLE_DEVICES=1), runs every (input_npz -> output_npz) job listed in a
JSON manifest with automatic OOM batch-size halving, and saves float32 quantiles.
"""

from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

import numpy as np
import torch


def load_model(name: str, device: str):
    if name == "timestral":
        from timestral import TimestralForecaster

        return TimestralForecaster.from_pretrained(
            "mistralai/Timestral-209M",
            device=device,
            revision="9874d252ab0aae16f7f7c999f98f98d6ad7d8365",
        )
    if name == "t0gamma":
        from t0 import T0Forecaster

        return (
            T0Forecaster.from_pretrained(
                "theforecastingcompany/t0-gamma",
                revision="fef67abad3eed4f227c7b536a6e8ee4e9ab1080d",
            )
            .eval()
            .to(device)
        )
    raise ValueError(f"Unsupported external model: {name}")


def run_batches(
    name: str,
    model,
    ctx: np.ndarray,
    horizon: int,
    cov: np.ndarray | None,
    levels: list[float],
    batch_size: int,
    device: str,
) -> tuple[np.ndarray, int]:
    outputs: list[np.ndarray] = []
    bs = int(batch_size)
    s = 0
    n = len(ctx)
    t0 = time.time()
    next_log = max(1, n // 5)
    with (
        torch.inference_mode(),
        torch.autocast("cuda", dtype=torch.bfloat16, enabled=device.startswith("cuda")),
    ):
        while s < n:
            e = min(s + bs, n)
            try:
                x = torch.as_tensor(ctx[s:e], device=device)
                c = None if cov is None else torch.as_tensor(cov[s:e], device=device)
                if name == "timestral":
                    pred = model.forecast(x, prediction_length=horizon, known_covariates=c)
                    q = torch.stack([pred.quantile(v)[:, 0] for v in levels], dim=-1)
                else:
                    q = model.predict(
                        x, horizon=horizon, quantile_levels=levels, future_covariates=c
                    ).quantiles
                if tuple(q.shape) != (e - s, horizon, len(levels)) or not torch.isfinite(q).all():
                    raise ValueError(f"Invalid {name} output shape/values: {q.shape}")
                outputs.append(q.float().cpu().numpy())
                s = e
                if s >= next_log or s == n:
                    rate = s / max(time.time() - t0, 1e-3)
                    print(
                        f"  [{name}] {s}/{n} ({100.0 * s / n:.0f}%, bs={bs}, {rate:.1f} ctx/s)",
                        flush=True,
                    )
                    next_log = s + max(1, n // 5)
            except torch.OutOfMemoryError:
                if bs <= 4:
                    raise
                bs = max(4, bs // 2)
                torch.cuda.empty_cache()
                print(f"  [{name}] OOM -> reducing batch_size to {bs}", flush=True)
    return np.concatenate(outputs, axis=0), bs


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, choices=["timestral", "t0gamma"])
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--batch-size", type=int, default=32)
    args = ap.parse_args()

    vis = os.environ.get("CUDA_VISIBLE_DEVICES", "")
    if vis != "1":
        raise RuntimeError(f"Safety abort: expected CUDA_VISIBLE_DEVICES='1', got {vis!r}")
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA not available in external worker")

    device = "cuda:0"
    print(
        f"[{args.model}] Loading on CUDA_VISIBLE_DEVICES={vis} ({torch.cuda.get_device_name(0)})",
        flush=True,
    )
    t_load = time.time()
    model = load_model(args.model, device)
    print(f"[{args.model}] Loaded in {time.time() - t_load:.1f}s", flush=True)

    jobs = json.loads(Path(args.manifest).read_text())
    bs = int(args.batch_size)
    for job in jobs:
        inp = Path(job["input"])
        outp = Path(job["output"])
        label = job.get("label", inp.stem)
        if outp.exists() and not job.get("overwrite", False):
            print(f"[{args.model}] Skipping cached {label}: {outp}", flush=True)
            continue
        data = np.load(inp)
        ctx = data["contexts"]
        horizon = int(data["horizon"])
        cov = data["covariates"] if "covariates" in data.files else None
        levels = [round(float(v), 6) for v in data["quantiles"]]
        t0 = time.time()
        print(
            f"[{args.model}] Starting {label}: N={len(ctx)}, L={ctx.shape[1]}, "
            f"H={horizon}, F={0 if cov is None else cov.shape[1]}",
            flush=True,
        )
        Q, bs = run_batches(args.model, model, ctx, horizon, cov, levels, bs, device)
        outp.parent.mkdir(parents=True, exist_ok=True)
        np.savez(outp, quantiles=Q.astype("float32"), levels=np.asarray(levels, dtype="float32"))
        print(
            f"[{args.model}] Saved {label} -> {outp.name} ({time.time() - t0:.1f}s)",
            flush=True,
        )


if __name__ == "__main__":
    main()
