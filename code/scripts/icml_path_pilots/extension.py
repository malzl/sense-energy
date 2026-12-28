"""Additional subhourly public tasks. Target histories only, no case subsampling."""

import argparse
import os
import sys
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
from panel import RESULT
from pathfm_matched import BATCH, CHECKPOINT, OUTPUT, REVISION, N, digest, infer, save, verify

EXTRA = RESULT / "extra"
TASKS = (
    "entsoe_15T",
    "entsoe_30T",
    "solar_with_weather_15T",
    "kdd_cup_2022_30T",
    "ETT_15T",
    "jena_weather_10T",
    "bizitobs_l2c_5T",
)


def prepare(repo):
    from pathfm_stream import tasks, windows

    specs = tasks(repo)
    EXTRA.mkdir(mode=0o700, exist_ok=True)
    stats = {}
    for name in TASKS:
        stream, cfg = specs[name]
        pieces = []
        h = cfg["horizon"]
        for b in windows(repo, cfg):
            n, dims, t = b["ctx"].shape
            x = np.full((n * dims, 8192), np.nan, np.float32)
            x[:, -t:] = b["ctx"].reshape(-1, t)
            pieces.append(
                dict(
                    ctx=x,
                    y=b["y"].transpose(0, 2, 1).reshape(-1, h),
                    tau=b["tau"].reshape(-1).astype(float),
                    se=b["se"].reshape(-1),
                    window=np.full(n * dims, b["window"], int),
                    dim=np.tile(np.arange(dims), n),
                    item=np.repeat(b["ids"], dims),
                )
            )
        arrays = {key: np.concatenate([p[key] for p in pieces]) for key in pieces[0]}
        x, y = arrays["ctx"], arrays["y"]
        good_y = np.isfinite(y).all(axis=1)
        good_x = np.isfinite(x[:, -1])
        se = arrays["se"]
        good_stats = np.isfinite(arrays["tau"]) & np.isfinite(se) & (se > 0)
        ids = np.flatnonzero(good_y & good_x & good_stats)
        selected = {k: v[ids] for k, v in arrays.items()}
        lead = np.flatnonzero(np.isfinite(selected["ctx"]).any(0)).min()
        selected["ctx"] = np.ascontiguousarray(selected["ctx"][:, lead:])
        np.testing.assert_array_equal(selected["tau"], np.nanmax(selected["ctx"][:, -h:], axis=1))
        assert len(np.unique(selected["window"])) == cfg["num_windows"]
        dest = EXTRA / f"{name}.npz"
        with NamedTemporaryFile(dir=EXTRA, delete=False) as tmp:
            np.savez(tmp, ids=ids, gap=0, horizon=h, seasonality=cfg["seasonality"], **selected)
        os.replace(tmp.name, dest)
        stats[name] = dict(
            stream=stream,
            raw=len(x),
            retained=len(ids),
            horizon=h,
            missing_y=int((~good_y).sum()),
            missing_last=int((~good_x).sum()),
            bad_stats=int((~good_stats).sum()),
            targets=list(b["targets"]),
            context=selected["ctx"].shape[1],
            sha256=digest(dest),
        )
        print(name, len(x), len(ids), selected["ctx"].shape, flush=True)
    save(EXTRA / "extension_manifest.json", stats)


def forecast(repo, weights):
    if os.getenv("CUDA_VISIBLE_DEVICES") != "0":
        raise RuntimeError("Set CUDA_VISIBLE_DEVICES=0 before launch.")
    os.environ.update(HF_HUB_OFFLINE="1", HF_HUB_DISABLE_TELEMETRY="1")
    streams = verify(repo, weights)
    sys.path.insert(0, str(repo.resolve() / "src"))
    import torch
    from pathfm import PathFMPipeline

    torch.set_num_threads(1)
    torch.manual_seed(42)
    np.random.seed(42)
    assert torch.cuda.device_count() == 1
    assert torch.cuda.mem_get_info(0)[0] >= 8 * 2**30
    params = dict(
        num_samples=N,
        steps=1,
        token_budget=32768,
        seed=42,
        sampler_method="parallel",
        source_sampling="stratified",
    )
    pipe = PathFMPipeline.from_pretrained(
        str(weights), device="cuda", local_files_only=True, **params
    )
    assert pipe.release_config["name"] == "PathFM-300M"
    records = {}
    with torch.inference_mode():
        for name in TASKS:
            src = EXTRA / f"{name}.npz"
            with np.load(src) as z:
                ctx = z["ctx"]
                h = int(z["horizon"])
                assert int(z["gap"]) == 0
            samples = infer(pipe, ctx, h, 0, streams[name])
            assert samples.shape == (len(ctx), N, h)
            dest = OUTPUT / f"{name}.npy"
            save(dest, samples)
            records[name] = dict(
                stream=streams[name],
                paths=list(samples.shape),
                input_sha256=digest(src),
                output_sha256=digest(dest),
            )
            print(name, samples.shape, flush=True)
    save(
        OUTPUT / "manifest_extension.json",
        dict(
            source_revision=REVISION,
            checkpoint=CHECKPOINT,
            settings=params,
            batch_size=BATCH,
            results=records,
            peak_reserved_bytes=torch.cuda.max_memory_reserved(),
        ),
    )


def main():
    p = argparse.ArgumentParser()
    p.add_argument("action", choices=["prepare", "forecast"])
    p.add_argument("--repo", type=Path, required=True)
    p.add_argument("--weights", type=Path)
    args = p.parse_args()
    os.umask(0o077)
    if args.action == "prepare":
        prepare(args.repo)
    else:
        forecast(args.repo, args.weights)


if __name__ == "__main__":
    main()
