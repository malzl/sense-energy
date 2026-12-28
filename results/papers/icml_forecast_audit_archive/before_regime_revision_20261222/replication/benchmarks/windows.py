"""Sample public univariate forecast windows. No model or network for cached inputs."""

import ast
import hashlib
import math
import os
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

HERE = Path(__file__).resolve().parent
HUB = Path(os.environ.get("HF_HUB_CACHE", Path.home() / ".cache/huggingface/hub"))
FEV = HUB / "datasets--autogluon--fev_datasets/snapshots/d3e7e720f4158eab03ebcb021f1cce779cd92acc"
GIFT_REV = "30841734ac5cfddbd0c3bad6d09d2b6b32becbb0"
GIFT_URL = f"https://huggingface.co/datasets/Salesforce/GiftEval/resolve/{GIFT_REV}/"
SEED = 482017


def candidates(task, path, n=256, context=512):
    """Uniform permutation of all eligible series, targets and windows before checks for missing values."""
    cols = ast.literal_eval(task.target) if task.target.startswith("[") else [task.target]
    tab = pq.read_table(path, columns=["timestamp", *cols], use_threads=False)
    clock = tab.column("timestamp").combine_chunks()
    lengths = np.diff(clock.offsets.to_numpy())
    wins = []
    for w in range(task.num_windows):
        if task.initial_cutoff.startswith("-"):
            end = lengths + int(task.initial_cutoff) + w * task.window_step_size
        else:
            offset = pd.DateOffset(
                days=(7 if task.task_name.endswith("1W") else 1) * w * task.window_step_size
            )
            date = (pd.Timestamp(task.initial_cutoff) + offset).to_datetime64()
            end = np.array(
                [np.searchsorted(s.values.to_numpy(), date, side="right") for s in clock]  # noqa: PD011 - PyArrow list scalar
            )
        for row in np.where((end >= task.min_context_length) & (end + task.horizon <= lengths))[0]:
            wins.extend((row, k, w, end[row]) for k in cols)
    rng = np.random.default_rng([83109, int(task.Index)])
    chosen = rng.permutation(len(wins))
    samples = []
    for i in chosen:
        row, col, w, end = wins[i]
        z = tab.column(col)[row].values  # noqa: PD011 - PyArrow list scalar
        start = max(0, end - context)
        v = z.slice(start, end + task.horizon - start).to_numpy(zero_copy_only=False).astype("f")
        x, y = v[: -task.horizon], v[-task.horizon :]
        assert len(y) == task.horizon and len(x) == end - start
        if not (np.isfinite(x).any() and np.isfinite(y).any()):
            continue
        x = np.where(np.isfinite(x), x, np.nan)
        x = pd.Series(x).ffill().fillna(0.0).to_numpy()
        if len(x) < 2:
            continue
        samples.append(
            (x, y, row, col, w, float(np.mean(np.abs(x))), str(clock[row].values[end].as_py()))  # noqa: PD011 - PyArrow list scalar
        )
        if len(samples) == n:
            break
    return samples, len(wins)


def fev():
    tasks = pd.read_csv(HERE / "fev_tasks.csv")
    specs = {"_".join(f.parent.relative_to(FEV).parts): f.parent for f in FEV.rglob("*.parquet")}
    for task in tasks.itertuples():
        s, c = candidates(task, specs[task.dataset_config], n=256)
        assert s and c == task.num_forecasts
        x = [v[0] for v in s]
        y = np.stack([v[1] for v in s])
        w = np.asarray([v[4] for v in s])
        times = [v[6] for v in s]
        yield task.Index, task.task_name, x, y, dict(window=w, start=times)


def draw(tbl, h, windows, i, dim):
    n = len(tbl) * dim * windows
    sample = []
    skipped = 0
    for j in np.random.default_rng([SEED, i]).permutation(n):
        pos, w = divmod(int(j), windows)
        row, col = divmod(pos, dim)
        seq = tbl["target"][row].values  # noqa: PD011 - PyArrow list scalar
        if pa.types.is_nested(seq.type):
            seq = seq[col].values  # noqa: PD011 - PyArrow list scalar
        end = len(seq) - (windows - w) * h
        start = max(0, end - 512)
        vals = seq.slice(start, end + h - start).to_numpy(zero_copy_only=False).astype("f")
        a, b = vals[:-h], vals[-h:]
        assert end > 0 and 0 < len(a) <= 512 and len(b) == h
        if not (np.isfinite(a).any() and np.isfinite(b).any()):
            skipped += 1
            continue
        x = np.full(512, np.nan, dtype="f")
        idx = np.maximum.accumulate(np.where(np.isfinite(a), np.arange(len(a)), -1))
        x[-len(a) :] = np.where(idx < 0, 0.0, a[idx])
        b[~np.isfinite(b)] = np.nan
        sample.append((x, b, row, col, w, end))
        if len(sample) >= 64:
            break
    assert sample, (i, h, windows, n)
    data = {
        name: np.stack(z)
        for name, z in zip(
            ["x", "y", "row", "column", "window", "end"], zip(*sample, strict=True), strict=True
        )
    }
    return data, n, skipped


def gift_chunk(path, sha, root):
    # With no local copy stream only one source at a time.
    with tempfile.TemporaryFile() as f:
        digest = hashlib.sha256()
        if root is None:
            import requests

            with requests.get(GIFT_URL + path, timeout=(15, 120), stream=True) as resp:
                resp.raise_for_status()
                for chunk in resp.iter_content(2**20):
                    digest.update(chunk)
                    f.write(chunk)
        else:
            with open(root / path, "rb") as local:
                for chunk in iter(lambda: local.read(2**20), b""):
                    digest.update(chunk)
                    f.write(chunk)
        if digest.hexdigest() != sha:
            raise ValueError(f"Different content at {path}")
        f.seek(0)
        return pa.ipc.open_stream(f).read_all()


def gift(root):
    tasks = pd.read_csv(HERE / "gift_tasks.csv")
    lengths_by_freq = dict(M=12, W=8, D=30, H=48, T=48, S=60)
    m4 = dict(A=6, Q=8, M=18, W=13, D=14, H=48)
    factor = dict(short=1, medium=10, long=15)
    for path, g in tasks.groupby("path", sort=False):
        tab = gift_chunk(path, g.sha256.iloc[0], root)
        target = tab["target"]
        nested = pa.types.is_nested(target[0].values.type)  # noqa: PD011 - PyArrow list scalar
        if nested:
            dim = pc.list_value_length(target).to_numpy()
            assert np.ptp(dim) == 0
            dim = int(dim[0])
            lengths = (
                pc.list_value_length(pc.list_flatten(target)).to_numpy().reshape(len(tab), dim)
            )
            assert np.all(lengths == lengths[:, :1])
        else:
            dim = 1
            lengths = pc.list_value_length(target).to_numpy()
        for r in g.itertuples():
            freq = tab["freq"][0].as_py().split("-")[0]
            assert freq == r.freq
            h = (m4 if r.dataset == "m4" else lengths_by_freq)[freq[-1]] * factor[r.term]
            nw = 1 if r.dataset == "m4" else min(20, max(1, math.ceil(0.1 * lengths.min() / h)))
            assert (h, nw) == (r.horizon, r.windows)
            d, n, _ = draw(tab, h, nw, r.Index, dim)
            assert (
                n == r.candidates
                and len(d["x"]) == r.n
                and np.isfinite(d["y"]).sum() == r.valid_targets
            )
            x = [a[np.isfinite(a)] for a in d["x"]]
            yield r.Index, r.task, x, d["y"], {}
        del tab, target
