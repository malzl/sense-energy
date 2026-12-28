"""PathFM-300M, matched histories, 32 native draws, offline GPU 0 only.

Outputs include individual trajectories. They must remain local.
"""

import argparse
import hashlib
import json
import os
import subprocess
import sys
import time
from importlib.metadata import version
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
import yaml
from panel import RESULT, inputs, sources

REVISION = "8a3a42c05ce84981bc0fa292d5503b3f2ea22a8b"
CHECKPOINT = "7a365c501033584acae524dc5fb7331306cf7156"
SHA = {
    "config.json": "09166e6071762aa0b8ead4d936ace156ffe338803a83150fec529d12c9fb36f1",
    "model.safetensors": "6d0cef666247b6209ff896a6465559f3997ec898e2e0ef78496b80b613d38855",
}
OUTPUT = RESULT / "pathfm"
N, BATCH = 32, 64


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def save(path, data):
    with NamedTemporaryFile(dir=path.parent, delete=False) as f:
        if path.suffix == ".json":
            f.write(json.dumps(data, indent=2).encode("utf-8"))
        else:
            np.save(f, data, allow_pickle=False)
    os.replace(f.name, path)


def verify(repo, weights):
    git = ["git", "-C", str(repo)]
    if subprocess.check_output(git + ["rev-parse", "HEAD"], text=True).strip() != REVISION:
        raise ValueError("Check the PathFM source revision.")
    if subprocess.check_output(git + ["status", "--short", "--", "src"]):
        raise ValueError("Use unmodified PathFM sources.")
    if any(digest(weights / k) != sha for k, sha in SHA.items()):
        raise ValueError("Unexpected checkpoint.")
    config = repo / "src/pathfm/benchmarks/protocols/fev-tasks.yaml"
    tasks = yaml.safe_load(config.read_text())["tasks"]
    streams = {
        t.get("task_name", t["dataset_config"]).replace("/", "__"): i for i, t in enumerate(tasks)
    }
    assert len(streams) == 100 and "sense" not in streams
    streams["sense"] = len(streams)
    return streams


def infer(pipe, ctx, horizon, gap, stream):
    import torch

    assert 0 < ctx.shape[1] <= 8192 and ctx.ndim == 2
    assert horizon + gap <= pipe.model_prediction_length
    pipe.set_stream(stream)
    batches = []
    for lo in range(0, len(ctx), BATCH):
        x = torch.tensor(ctx[lo : lo + BATCH, None, :], dtype=torch.float32)
        samples = pipe.predict_samples(
            x, prediction_length=horizon + gap, batch_size=BATCH, cross_learning=False
        )
        z = torch.stack(samples)[:, 0, :, gap:].float().cpu().numpy()
        assert z.shape == (len(x), N, horizon) and np.isfinite(z).all()
        batches.append(z)
        if (lo + BATCH) % 2048 == 0:
            print("Stream", stream, "complete", lo + BATCH, "of", len(ctx), flush=True)
    return np.concatenate(batches)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--repo", type=Path, required=True)
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--out", type=Path, default=OUTPUT)
    parser.add_argument("--full-sense", action="store_true")
    args = parser.parse_args()
    if os.getenv("CUDA_VISIBLE_DEVICES") != "0":
        raise RuntimeError("Set CUDA_VISIBLE_DEVICES=0 before launch.")
    os.environ.update(HF_HUB_OFFLINE="1", HF_HUB_DISABLE_TELEMETRY="1")
    os.umask(0o077)
    streams = verify(args.repo, args.weights)
    sys.path.insert(0, str(args.repo.resolve() / "src"))
    import torch
    from pathfm import PathFMPipeline

    torch.set_num_threads(1)
    torch.manual_seed(42)
    np.random.seed(42)
    assert torch.cuda.device_count() == 1
    free, total = torch.cuda.mem_get_info(0)
    print(
        torch.cuda.get_device_name(0),
        "available MiB",
        free // 2**20,
        "of",
        total // 2**20,
        flush=True,
    )
    if free < 8 * 2**30:
        raise RuntimeError("Wait for available GPU memory on GPU 0.")
    params = dict(
        num_samples=N,
        steps=1,
        token_budget=32768,
        seed=42,
        sampler_method="parallel",
        source_sampling="stratified",
    )
    pipe = PathFMPipeline.from_pretrained(
        str(args.weights), device="cuda", local_files_only=True, **params
    )
    assert pipe.release_config["name"] == "PathFM-300M"
    meta = dict(
        source_revision=REVISION,
        checkpoint=CHECKPOINT,
        sha256=SHA,
        settings=params,
        versions={
            k: version(k)
            for k in [
                "torch",
                "chronos-forecasting",
                "transformers",
                "numpy",
                "pyarrow",
                "safetensors",
            ]
        },
        device=torch.cuda.get_device_name(0),
        batch_size=BATCH,
        results={},
    )
    out = args.out
    out.mkdir(mode=0o700, parents=True, exist_ok=True)
    if out.stat().st_mode & 0o077:
        raise PermissionError("Use a private output directory.")
    start = time.monotonic()
    with torch.inference_mode():
        for source in ["sense"] if args.full_sense else sources():
            d = inputs(source, full=args.full_sense)
            target_steps = d["y"].shape[1]
            x = np.ascontiguousarray(d["ctx"], dtype=np.float32)
            gap = d["gap"]
            assert gap == (15 if source == "sense" else 0)
            assert len(x) == len(d["ids"]) == len(d["y"])
            stem = source
            stream = streams[source]
            if args.full_sense:
                # Preserve the exact initial predictions, including the selected noise.
                # The additional cases use a separate stream. Never re-use the noise
                # across distinct groups of cases.
                assert x.shape == (18535, 8192) and gap == 15 and target_steps == 48
                subset = inputs("sense")
                idx = np.searchsorted(d["ids"], subset["ids"])
                np.testing.assert_array_equal(d["ids"][idx], subset["ids"])
                np.testing.assert_array_equal(x[idx], subset["ctx"])
                z = np.empty((len(x), N, target_steps), dtype=np.float32)
                z[idx] = infer(pipe, x[idx], target_steps, gap, stream)
                remaining = np.flatnonzero(~np.isin(d["ids"], subset["ids"]))
                assert len(remaining) == 16487
                z[remaining] = infer(pipe, x[remaining], target_steps, gap, stream + 1)
                stream = {"initial": stream, "additional": stream + 1}
                stem = "sense_full"
            else:
                z = infer(pipe, x, target_steps, gap, stream)
            dest = out / (stem + ".npy")
            save(dest, z)
            meta["results"][stem] = dict(
                context=list(x.shape),
                gap=gap,
                paths=list(z.shape),
                stream=stream,
                context_sha256=hashlib.sha256(x.tobytes()).hexdigest(),
                ids_sha256=hashlib.sha256(np.asarray(d["ids"], dtype="<i8").tobytes()).hexdigest(),
                output_sha256=digest(dest),
            )
            print(
                source,
                z.shape,
                "elapsed",
                round(time.monotonic() - start, 1),
                "peak MiB",
                torch.cuda.max_memory_reserved() // 2**20,
                flush=True,
            )
    if not args.full_sense:
        rows = meta["results"]
        assert rows["sense"]["paths"] == [2048, 32, 48]
        assert (
            len(rows) == 32 and sum(v["paths"][0] for k, v in rows.items() if k != "sense") == 7075
        )
    meta["peak_reserved_bytes"] = torch.cuda.max_memory_reserved()
    meta["evaluation_seconds"] = time.monotonic() - start
    save(out / ("manifest_full.json" if args.full_sense else "manifest.json"), meta)


if __name__ == "__main__":
    main()
