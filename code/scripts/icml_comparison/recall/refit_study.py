"""Independent fits of the history and issue-time comparisons."""

import argparse
import hashlib
import os
from pathlib import Path
from types import SimpleNamespace
import numpy as np
from analyse import DEST

ROOT = Path(__file__).resolve().parent
REG = DEST
BITS = DEST / "study_bits"
PANELS = ("uci", "sense")
PASSES = (1, 2, 4, 8, 16)


def plan(stage):
    if stage == "base":
        yield "history", 0, 6100, None, 50
    elif stage == "history":
        for i in range(5):
            for pct in (70, 50):
                yield "history", 0, 6101 + i, i, pct
    elif stage == "seeds":
        for k in (1, 2, 3):
            for task in ("fixed", "fresh"):
                yield task, k, 6200 + k, None, 50
    elif stage == "repeat":
        for k in (1, 2, 3):
            for i in range(5):
                yield "repeat", k, 6300 + 10 * k + i, i, 70
    else:
        raise ValueError(stage)


def spec(src, task, k, seed, fold, pct):
    n = {"sense": 993, "uci": 1200}[src]
    key = f"study_{src}_{task}_{seed}"
    register = (
        REG / f"register_{src}_tiny_718_issue.npy" if task == "fixed" else BITS / (key + ".npy")
    )
    test = (
        None
        if fold is None
        else np.array_split(np.random.default_rng(411089 + k).permutation(n), 5)[fold]
    )
    return SimpleNamespace(filename=key + f"_{pct}.npz", holdout=test, register=register, n=n)


def generate():
    import secrets

    BITS.mkdir(exist_ok=True)
    for src in PANELS:
        for stage in ("base", "history", "seeds", "repeat"):
            for args in plan(stage):
                x = spec(src, *args)
                if x.register.is_file():
                    continue
                assert x.register.parent == BITS
                bit = np.unpackbits(np.frombuffer(secrets.token_bytes((x.n + 7) // 8), dtype="u1"))[
                    : x.n
                ]
                with x.register.open("xb") as f:
                    np.save(f, bit)


def verify(root):
    pred = root / "history_prediction.json"
    checksum = (root / "history_prediction_sha256.txt").read_text().split()[0]
    assert hashlib.sha256(pred.read_bytes()).hexdigest() == checksum
    import json

    holds = json.loads(pred.read_text())["assignments"]
    for src in PANELS:
        for stage in ("base", "history", "seeds", "repeat"):
            for args in plan(stage):
                f = spec(src, *args).register
                assert hashlib.sha256(f.read_bytes()).hexdigest() == holds[f.name]


def train(stage, root):
    import torch
    from allocation import single

    if stage != "base":
        verify(root)
    assert os.environ["CUDA_VISIBLE_DEVICES"] == "0" and torch.cuda.device_count() == 1
    torch.cuda.set_per_process_memory_fraction(
        7 * 1024**3 / torch.cuda.get_device_properties(0).total_memory
    )
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision("high")
    DEST.mkdir(parents=True, exist_ok=True)
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for src in PANELS:
            for task, k, seed, fold, pct in plan(stage):
                x = spec(src, task, k, seed, fold, pct)
                x.bit = np.load(x.register)
                fn = DEST / x.filename
                if fn.is_file():
                    with np.load(fn) as f:
                        np.testing.assert_array_equal(x.bit, f["bit"])
                        if "cr_16" in f.files:
                            continue
                design = "history" if task == "history" else "issue"
                args = SimpleNamespace(
                    mix=pct,
                    shared_weight=design == "history",
                    folds=fold is not None,
                    forward=True,
                    randomise=True,
                    background=False,
                    flip=False,
                    rotate=False,
                    percent=100,
                    epochs=PASSES,
                    batch=64,
                    study=x,
                )
                print(x.filename, flush=True)
                single(src, "tiny", seed, design, args)
                torch.cuda.synchronize()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("stage", choices=["generate", "base", "history", "seeds", "repeat", "verify"])
    p.add_argument("--root", type=Path, default=ROOT)
    args = p.parse_args()
    if args.stage == "generate":
        generate()
    elif args.stage == "verify":
        verify(args.root)
    else:
        train(args.stage, args.root)
