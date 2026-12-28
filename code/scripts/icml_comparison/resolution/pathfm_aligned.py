"""PathFM-300M on the matched resolution panel. GPU 0 only, no network calls."""

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
from aligned import ROOT
from pathfm_matched import BATCH, CHECKPOINT, REVISION, N, digest, infer, save, verify


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--repo", type=Path, required=True)
    p.add_argument("--weights", type=Path, required=True)
    args = p.parse_args()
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
    assert torch.cuda.mem_get_info(0)[0] >= 8 * 2**30
    # Keep a 5 GiB ceiling on this process on the shared device.
    torch.cuda.set_per_process_memory_fraction(5 * 2**30 / torch.cuda.mem_get_info(0)[1], 0)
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
    records = {}
    start = time.monotonic()
    dst = ROOT / "pathfm"
    dst.mkdir(mode=0o700, parents=True, exist_ok=True)
    metadata = json.loads((ROOT / "alignment.json").read_text())
    with torch.inference_mode():
        for source, info in metadata.items():
            stream = streams[info["name"]]
            assert stream == info["stream"]
            for key, details in info["grids"].items():
                file = ROOT / "data" / f"{key}.npz"
                assert digest(file) == details["sha256"]
                with np.load(file) as f:
                    ctx = f["ctx"]
                    h = int(f["horizon"])
                    gap = int(f["gap"])
                assert len(ctx) == info["selected"] and h * details["minutes"] == 1440
                assert gap * details["minutes"] == (480 if source == "sense" else 0)
                samples = infer(pipe, ctx, h, gap, stream)
                assert samples.shape == (len(ctx), N, h)
                dest = dst / f"{key}.npy"
                save(dest, samples)
                records[key] = dict(
                    stream=stream,
                    paths=list(samples.shape),
                    input_sha256=details["sha256"],
                    output_sha256=digest(dest),
                )
                print(
                    key,
                    samples.shape,
                    round(time.monotonic() - start, 1),
                    torch.cuda.max_memory_reserved() // 2**20,
                    flush=True,
                )
    assert len(records) == 21
    save(
        dst / "manifest.json",
        dict(
            source_revision=REVISION,
            checkpoint=CHECKPOINT,
            settings=params,
            batch_size=BATCH,
            results=records,
            peak_reserved_bytes=torch.cuda.max_memory_reserved(),
            seconds=time.monotonic() - start,
        ),
    )


if __name__ == "__main__":
    main()
