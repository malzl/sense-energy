"""PathFM-125M native public scenarios using local files and four CPU threads.

Run this file with the project Python. PATHFM_ROOT must contain model/ from
autogluon/pathfm-125m revision 18038c93c5188de3323c036c902821102d9e4179
and PathFM/src from github.com/autogluon/PathFM revision
8a3a42c05ce84981bc0fa292d5503b3f2ea22a8b. Each item gets the complete
fresh.batches() historical context and no other information. The first
prediction is the step immediately after its cutoff. No clipping is applied.
Seed 42 fixes the stratified draws. The stream key for each batch of up to
24 series is its starting row in the concatenated fresh.batches() enumeration.
All horizons fit within a single native forecast. We use one parallel step.
Only float32 public predictions are written. No labels or contexts are stored.
"""

import hashlib
import os
import sys
import time
from pathlib import Path

os.environ.update(
    CUDA_VISIBLE_DEVICES="",
    HF_HUB_OFFLINE="1",
    HF_HUB_DISABLE_TELEMETRY="1",
    OPENBLAS_NUM_THREADS="1",
    OMP_NUM_THREADS="4",
    MKL_NUM_THREADS="4",
)
ROOT = Path(os.environ.get("PATHFM_ROOT", "/tmp/paths-XcKXbusG"))
sys.path.insert(0, str(ROOT / "PathFM/src"))
import numpy as np
import torch
from fresh import batches
from pathfm import PathFMPipeline

OUTPUT = Path("/tmp/sense_pfn_fresh_pathfm.npz")


@torch.inference_mode()
def generate():
    for fn, expected in {
        "config.json": "5ee65deabff04a44ceb93d8d32ddb4dd7c359310921f1a06d1d413e8a2d7088f",
        "model.safetensors": "69ad3b4b9ed31677e09b54c5acde2a1fb3e6c2e4021ecd4fd6f36905970c01d2",
    }.items():
        with (ROOT / "model" / fn).open("rb") as src:
            assert hashlib.file_digest(src, "sha256").hexdigest() == expected
    torch.manual_seed(42)
    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)
    fc = PathFMPipeline.from_pretrained(
        str(ROOT / "model"),
        device="cpu",
        num_samples=16,
        seed=42,
        steps=1,
        sampler_method="parallel",
        source_sampling="stratified",
        local_files_only=True,
    )
    results = {}
    start = time.monotonic()
    stream = 0
    for task, context, target, _, _ in batches():
        h = target.shape[-1]
        x = torch.from_numpy(context.astype(np.float32))[:, None, :]
        out = []
        for i in range(0, len(x), 24):
            part = x[i : i + 24]
            fc.set_stream(stream)
            y = (
                torch.stack(fc.predict_samples(part, prediction_length=h))[:, 0]
                .float()
                .cpu()
                .numpy()
            )
            assert y.shape == (len(part), 16, h) and np.isfinite(y).all()
            if stream == 0:
                fc.set_stream(0)
                check = (
                    torch.stack(fc.predict_samples(part, prediction_length=h))[:, 0]
                    .float()
                    .cpu()
                    .numpy()
                )
                np.testing.assert_array_equal(y, check)
            out.append(y)
            stream += len(part)
        assert task not in results
        results[task] = np.concatenate(out, axis=0)
        print(task, results[task].shape, stream, round(time.monotonic() - start, 1), flush=True)
    return results


if __name__ == "__main__":
    results = generate()
    np.savez(OUTPUT, **results)
    with np.load(OUTPUT, allow_pickle=False) as archive:
        assert archive.files == list(results)
        for key in results:
            np.testing.assert_array_equal(archive[key], results[key])
    print(OUTPUT, OUTPUT.stat().st_size, "bytes")
