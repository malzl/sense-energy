"""Chronological evaluation of a frozen Chronos-Bolt checkpoint on two public panels.

No GPU. Only score components are retained. Run from the repository root.
"""

import argparse
import hashlib
import os
import subprocess
import sys
import time
from pathlib import Path

os.environ.update(
    CUDA_VISIBLE_DEVICES="",
    HF_HUB_OFFLINE="1",
    HF_HUB_DISABLE_PROGRESS_BARS="1",
    OPENBLAS_NUM_THREADS="1",
    MKL_NUM_THREADS="2",
    OMP_NUM_THREADS="2",
    NUMEXPR_NUM_THREADS="1",
    RAYON_NUM_THREADS="1",
)
import numpy as np

ROOT = Path(__file__).resolve().parents[4]
OUT = ROOT / "results/experiments/icml_comparison/rollgrid"
REV = "d3e7e720f4158eab03ebcb021f1cce779cd92acc"
DATA = Path(
    os.environ.get(
        "ROLLGRID_DATA",
        Path.home()
        / ".cache/huggingface/hub"
        / "datasets--autogluon--fev_datasets/snapshots"
        / REV,
    )
)
MODEL = Path(os.environ.get("ROLLGRID_BOLT", "/tmp/sense-icml27-bolt"))
PANELS = {
    "M_DENSE": (30, 2019, "0c01118a90497996a3f5a3bdd53ddd0439c263fd5c9edaee87f16237602fa31f"),
    "LOOP_SEATTLE": (323, 2015, "1f08997bcb618d125c469ae6cdc6bb9d2fe9e981d32230084c08732e128fdf8f"),
}
WEIGHTS = {
    "config.json": "278f0086733031635fb1c861cb01c1bad6477420c7fcb19381a2993e335785e0",
    "model.safetensors": "75068728d376d2bec670379eeef4bfb4d24c0cfe24d957451f8d19b447030a32",
}
HOURS = (3, 5, 7)
HORIZON = {3: 4, 5: 3, 7: 2}
FACTORS = (*range(1, 9), 10, 12, 14)
CONTEXT = 315
ORIGINS = np.arange(12, 84) * 105
INITIAL = 24
LABELS = ["crps", "lower", "upper", "mae"]
# rows in the files use (origin, series, block, metric)
assert len(ORIGINS) == 72 and ORIGINS[-1] + 4 * max(HOURS) <= 8760
assert all(CONTEXT % h == 0 and not (ORIGINS % h).any() for h in HOURS)
assert 4 * max(FACTORS) <= 64 and CONTEXT // min(HOURS) * max(FACTORS) <= 2048


def digest(path):
    with open(path, "rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def panel(name):
    import pandas as pd
    import pyarrow as pa
    import pyarrow.parquet as pq

    pa.set_cpu_count(1)
    pa.set_io_thread_count(1)
    n, year, sha = PANELS[name]
    file = DATA / name / "1H/train-00000-of-00001.parquet"
    assert digest(file) == sha
    table = pq.read_table(file, columns=["id", "timestamp", "target"], use_threads=False)
    frame = table.to_pandas(use_threads=False).sort_values("id")
    assert len(frame) == n == frame.id.nunique()
    expected = pd.date_range(f"{year}-01-01", periods=8760, freq="h")
    assert all(np.array_equal(t[-8760:], expected.to_numpy()) for t in frame.timestamp)
    hourly = np.stack([t[-8760:] for t in frame.target]).astype(float)
    assert np.isfinite(hourly).all() and (hourly >= 0).all()
    # Scales come strictly before the first origin. Same denominator on every grid.
    scale = hourly[:, : ORIGINS[0]].mean(1)
    assert np.all(scale > 0)
    return hourly, scale


def samples(hourly, r):
    # All origins and all blocks are anchored to 1 January 00:00 of the final year.
    context = hourly[:, ORIGINS[:, None] + np.arange(-CONTEXT, 0)].transpose(1, 0, 2)
    future = hourly[:, ORIGINS[:, None] + np.arange(4 * r)].transpose(1, 0, 2)
    x = context.reshape(-1, CONTEXT // r, r).mean(-1)
    y = future.reshape(-1, 4, r).mean(-1)
    return x, y, context.reshape(-1, CONTEXT)


def scores(q, y):
    """CRPS under common ranks, conservative coupling bounds and error of mean medians."""
    deciles = np.sort(q.astype(float), axis=-1).mean(-2)
    z = np.repeat(deciles, [3, 2, 2, 2, 2, 2, 2, 2, 3], axis=-1)
    a = abs(z - y[:, :, None]).mean(-1)
    b = abs(z.mean(-1) - y)
    d = (z * ((2 * np.arange(20) + 1) / 20 - 1)).mean(-1)
    s = a - d
    lower = np.maximum(0, b - d)
    upper = (a + b) / 2
    if q.shape[2] == 1:
        lower = upper = s
    assert (lower <= s + 1e-8).all() and (s <= upper + 1e-8).all()
    return np.stack((s, lower, upper, abs(deciles[..., 4] - y)), axis=-1)


def path(name, r, f):
    return OUT / f"{name}_{r}h_{f}.npy"


def predict(net, hourly, r, f, batch=128):
    import torch

    x, y, context = samples(hourly, r)
    n = len(y)
    steps = f if f else r
    losses = np.empty((n, 4, len(LABELS)))
    for start in range(0, n, batch):
        sl = slice(start, start + batch)
        xx = context[sl] if not f else np.repeat(x[sl], f, axis=1)
        inp = torch.from_numpy(np.ascontiguousarray(xx, dtype=np.float32))
        q = net(context=inp).quantile_preds[:, :, : 4 * steps].numpy()
        q = q.transpose(0, 2, 1).reshape(len(q), 4, steps, 9)
        losses[sl] = scores(q, y[sl])
    return losses.reshape(len(ORIGINS), len(hourly), 4, -1)


def run(worker, workers):
    import torch

    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    from chronos.chronos_bolt import ChronosBoltModelForForecasting

    assert os.environ["CUDA_VISIBLE_DEVICES"] == "" and not torch.cuda.is_available()
    for name, sha in WEIGHTS.items():
        assert digest(MODEL / name) == sha
    model = ChronosBoltModelForForecasting.from_pretrained(MODEL, local_files_only=True).eval()
    np.testing.assert_allclose(model.quantiles.flatten().numpy(), np.arange(1, 10) / 10)
    assert next(model.parameters()).device.type == "cpu"
    with torch.inference_mode():
        for name in PANELS:
            hourly, _ = panel(name)
            # Balance work by input length. Forecast with hourly input (f=0) once per grid.
            tasks = [(r, f) for r in HOURS for f in (0, *FACTORS)]
            loads = np.zeros(workers)
            todo = []
            for r, f in sorted(tasks, key=lambda a: -(a[1] or a[0]) / a[0]):
                i = int(loads.argmin())
                loads[i] += (f or r) / r
                if i == worker:
                    todo.append((r, f))
            for r, f in todo:
                dest = path(name, r, f)
                if dest.exists():
                    continue
                t = time.monotonic()
                result = predict(model, hourly, r, f)
                assert np.isfinite(result).all() and result.min() > -1e-8
                tmp = dest.with_suffix(".partial.npy")
                np.save(tmp, result, allow_pickle=False)
                tmp.replace(dest)
                print(
                    time.strftime("%H:%M:%S", time.gmtime()),
                    name,
                    r,
                    f,
                    f"{time.monotonic() - t:.2f} s",
                    flush=True,
                )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=3, choices=[1, 2, 3])
    parser.add_argument("--worker", type=int, default=None)
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    if args.worker is not None:
        run(args.worker, args.workers)
        return
    cpus = sorted(os.sched_getaffinity(0))[: 2 * args.workers]
    assert len(cpus) == 2 * args.workers
    procs = []
    for i in range(args.workers):
        group = ",".join(str(k) for k in cpus[2 * i : 2 * i + 2])
        cmd = [
            "taskset",
            "-c",
            group,
            sys.executable,
            "-B",
            __file__,
            "--worker",
            str(i),
            "--workers",
            str(args.workers),
        ]
        procs.append(subprocess.Popen(cmd))
    status = [p.wait() for p in procs]
    assert not any(status), status


if __name__ == "__main__":
    main()
