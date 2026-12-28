"""Extend the corrected SENSE panel with signed and absolute increment queries.

Use the Chronos environment for 'forecast' with CUDA_VISIBLE_DEVICES=0.
Use the repository Python environment for 'controls' without a GPU.
"""

import argparse
import os
import time

import numpy as np
import pandas as pd
from panel import CACHE, RESULT, inputs

DATA = RESULT / "base/sense_full.npz"
CONTROLS = RESULT / "controls/base/sense_full.npz"


def save(dest, **arrays):
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(f".{os.getpid()}.partial.npz")
    np.savez(tmp, **arrays)
    tmp.replace(dest)


def chunks(ids):
    assert (np.diff(ids) > 0).all()
    for i in np.unique(ids // 1024):
        begin, end = ids.searchsorted([i * 1024, (i + 1) * 1024])
        yield CACHE / f"part_{i * 1024:06d}.npz", slice(begin, end), ids[begin:end] - i * 1024


def forecast():
    if os.environ.get("CUDA_VISIBLE_DEVICES") != "0":
        raise RuntimeError("The forecast must run on physical GPU 0 only.")
    import torch
    from forecast import load, runbatch

    torch.manual_seed(729)
    torch.set_num_threads(1)
    start = time.monotonic()
    d = inputs("sense", full=True)
    model, levels = load("base")
    np.testing.assert_array_equal(levels, np.load(CACHE / "levels.npy"))
    al = np.load(CACHE / "agg_levels.npy")
    idx = np.array([np.argmin(abs(p - levels)) for p in al])
    np.testing.assert_array_equal(levels[idx], al)
    n, h = d["y"].shape
    assert (n, h, d["gap"]) == (18535, 48, 15)
    m = np.eye(h, dtype=bool)
    m[0, :] = True
    m[:, 0] = False
    # Query the largest in-day ramp as well as a singleton for each adjacent pair.
    q = np.empty((n, h, len(levels)), dtype=np.float32)
    qd, q_abs = np.empty_like(q), np.empty_like(q)
    inc = np.empty((n, h - 1, len(al)), dtype=np.float32)
    abs_max = np.empty((n, len(levels)), dtype=np.float32)
    for path, sel, ind in chunks(d["ids"]):
        with np.load(path) as f:
            q[sel] = f["q"][ind]
    with torch.inference_mode():
        for i in range(0, n, 32):
            s = slice(i, i + 32)
            ctx = torch.as_tensor(d["ctx"][s], dtype=torch.float32, device="cuda")
            delta = torch.diff(ctx, dim=1, prepend=torch.full_like(ctx[:, :1], torch.nan))
            y, _ = runbatch(model, "base", delta, h, d["gap"], levels)
            a, agg = runbatch(model, "base", delta.abs(), h, d["gap"], levels, m)
            qd[s] = y.cpu().numpy()
            q_abs[s] = a.clamp(min=0).cpu().numpy()
            inc[s] = agg[:, 1:, 1, idx].clamp(min=0).cpu().numpy()
            abs_max[s] = agg[:, 0, 1].clamp(min=0).cpu().numpy()
            if i % 1024 == 0 or i + 32 >= n:
                print("forecast", min(i + 32, n), round(time.monotonic() - start, 1), flush=True)
    assert all(np.isfinite(v).all() for v in (q, qd, q_abs, inc, abs_max))
    with np.load(RESULT / "base/sense.npz") as f:
        rows = d["ids"].searchsorted(f["ids"])
        np.testing.assert_array_equal(f["ids"], d["ids"][rows])
        np.testing.assert_array_equal(f["y"], d["y"][rows])
        for name, a in (("q", q), ("qd", qd)):
            ref = f[name]
            scale = np.mean(np.abs(ref))
            print(
                name,
                "pilot mean absolute discrepancy / mean absolute value",
                float(np.mean(np.abs(a[rows] - ref)) / scale),
                flush=True,
            )
    keep = {key: d[key] for key in ("ids", "gap", "y", "se", "tau", "window")}
    save(
        DATA,
        **keep,
        levels=levels,
        agg_levels=al,
        q=q,
        qd=qd,
        q_abs=q_abs,
        inc=inc,
        abs_max=abs_max,
    )
    print("Forecasts complete", round(time.monotonic() - start, 1), flush=True)


def controls():
    import hashlib
    from concurrent.futures import ThreadPoolExecutor

    from baselines import paths

    start = time.monotonic()
    d = inputs("sense", full=True)
    with np.load(DATA) as f:
        np.testing.assert_array_equal(f["ids"], d["ids"])
        np.testing.assert_array_equal(f["y"], d["y"])
        q, qd, levels, al = f["q"], f["qd"], f["levels"], f["agg_levels"]
    keep = ~pd.read_csv(CACHE / "masks.csv").kind.str.startswith("held").to_numpy()
    masks = np.load(CACHE / "masks.npy")[keep]
    assert masks.shape == (221, 48) and masks.all(1).sum() == 1
    methods = ("baron", "asktwice", "baron_rank", "asktwice_rank", "daily_extrema", "implied_ar")
    output = {k: np.empty((len(q), 32, 48), dtype=np.float32) for k in methods}
    seed = int.from_bytes(hashlib.sha256(b"sense_full").digest()[:4], "little")

    def batch(i, sel, agg):
        s = slice(i, min(i + 64, sel.stop))
        a = agg[s.start - sel.start : s.stop - sel.start]
        result = paths(
            d["ctx"][s],
            q[s],
            qd[s],
            levels,
            a,
            masks,
            al,
            n=32,
            seed=[729, seed, i],
            methods=methods,
        )
        for name in methods:
            output[name][s] = result[name]
        shared = np.sort(output["asktwice_rank"][s], 1)
        for name in ["baron_rank", "implied_ar"]:
            np.testing.assert_array_equal(np.sort(output[name][s], 1), shared)

    # Each worker writes a disjoint slice and uses its own deterministic seed.
    with ThreadPoolExecutor(max_workers=4) as workers:
        for path, sel, ind in chunks(d["ids"]):
            with np.load(path) as f:
                np.testing.assert_array_equal(q[sel], f["q"][ind])
                agg = f["agg"][ind][:, keep]
            jobs = [workers.submit(batch, i, sel, agg) for i in range(sel.start, sel.stop, 64)]
            for job in jobs:
                job.result()
            print("controls", sel.stop, round(time.monotonic() - start, 1), flush=True)
    assert all(np.isfinite(v).all() for v in output.values())
    save(CONTROLS, **output)
    print("Controls complete", round(time.monotonic() - start, 1), flush=True)


def main():
    os.umask(0o077)
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=["forecast", "controls"])
    args = parser.parse_args()
    if args.mode == "forecast":
        forecast()
    else:
        controls()


if __name__ == "__main__":
    main()
