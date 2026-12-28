"""Sample up to 64 valid scalar forecast instances per GIFT-Eval task."""

import argparse
import math
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from hashlib import sha256
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import requests

ROOT = Path(__file__).resolve().parents[5]
OUT = ROOT / "results/experiments/icml_comparison/followup/gift_windows"
REV = "30841734ac5cfddbd0c3bad6d09d2b6b32becbb0"
URL = f"https://huggingface.co/datasets/Salesforce/GiftEval/resolve/{REV}/"
ALIASES = {
    "loop_seattle": "LOOP_SEATTLE",
    "m_dense": "M_DENSE",
    "sz_taxi": "SZ_TAXI",
    "car_parts": "car_parts_with_missing",
    "kdd_cup_2018": "kdd_cup_2018_with_missing",
    "temperature_rain": "temperature_rain_with_missing",
    "saugeen": "saugeenday",
}
BASE = dict(M=12, W=8, D=30, H=48, T=48, S=60)
M4 = dict(A=6, Q=8, M=18, W=13, D=14, H=48)
MULT = dict(short=1, medium=10, long=15)
SEED = 482017


def tasks():
    t = pd.read_csv(OUT.parent / "gift/public_tasks.csv").iloc[:, :4].copy()
    assert len(t) == t.task.nunique() == 97
    mixed = t.groupby("dataset").freq.nunique()
    # Jena weather has several resolutions. For one-frequency data use the named directory.
    t["path"] = [
        (
            (name.split("/")[0])
            if ds == "m4"
            else ALIASES.get(ds, ds) + ("/" + fr if mixed[ds] > 1 else "")
        )
        + "/data-00000-of-00001.arrow"
        for ds, fr, name in zip(t.dataset, t.freq, t.task, strict=True)
    ]
    return t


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


def process(path, group):
    file = OUT / "parts" / f"{group.index[0]:03d}.csv"
    if file.exists() and all((OUT / f"{i:03d}.npz").is_file() for i in group.index):
        cached = pd.read_csv(file)
        if cached.task.tolist() == group.task.tolist() and (cached.path == path).all():
            return cached.to_dict("records")
    with tempfile.TemporaryFile() as f:
        digest = sha256()
        with requests.get(URL + path, timeout=(8, 45), stream=True) as resp:
            resp.raise_for_status()
            for chunk in resp.iter_content(2**20):
                f.write(chunk)
                digest.update(chunk)
        size = f.tell()
        f.seek(0)
        tbl = pa.ipc.open_stream(f).read_all()
    fr = tbl["freq"][0].as_py()
    assert group.freq.eq(group.freq.iloc[0]).all()
    assert fr.split("-")[0] == group.freq.iloc[0], (path, fr)
    z = tbl["target"]
    nested = pa.types.is_nested(z[0].values.type)  # noqa: PD011 - PyArrow list scalar
    if nested:
        dims = pc.list_value_length(z).to_numpy()
        assert dims.min() == dims.max()
        dim = int(dims.min())
        lengths = pc.list_value_length(pc.list_flatten(z)).to_numpy().reshape(len(tbl), dim)
        assert np.all(lengths == lengths[:, :1])
    else:
        dim = 1
        lengths = pc.list_value_length(z).to_numpy()
    minimum = int(lengths.min())
    results = []
    for r in group.itertuples():
        m4 = r.dataset == "m4"
        h = (M4 if m4 else BASE)[r.freq[-1]] * MULT[r.horizon]
        windows = 1 if m4 else min(20, max(1, math.ceil(0.1 * minimum / h)))
        d, n, skipped = draw(tbl, h, windows, r.Index, dim)
        np.savez_compressed(OUT / f"{r.Index:03d}.npz", **d)
        results.append(
            dict(
                id=r.Index,
                task=r.task,
                dataset=r.dataset,
                freq=r.freq,
                horizon=h,
                n=len(d["x"]),
                windows=windows,
                candidates=n,
                rows=len(tbl),
                dimensions=dim,
                min_length=minimum,
                rejected=skipped,
                valid_targets=np.isfinite(d["y"]).sum(),
                path=path,
                sha256=digest.hexdigest(),
                size=size,
            )
        )
    pd.DataFrame(results).to_csv(file, index=False)
    return results


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=3)
    args = parser.parse_args()
    (OUT / "parts").mkdir(exist_ok=True, parents=True)
    t = tasks()

    def retry(path, group):
        for k in range(3):
            try:
                return process(path, group)
            except requests.RequestException:
                if k == 2:
                    raise
                time.sleep(2**k)

    rows = []
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        jobs = {pool.submit(retry, p, g): p for p, g in t.groupby("path", sort=False)}
        for fut in as_completed(jobs):
            try:
                rows.extend(fut.result())
                print(len(rows), jobs[fut], flush=True)
            except Exception as e:
                print("ERR", jobs[fut], repr(e)[:160], flush=True)
    tab = pd.DataFrame(rows).sort_values("id")
    assert tab.task.tolist() == t.task.tolist()
    tab.to_csv(OUT / "index.csv", index=False)
    print(tab[["n", "valid_targets", "candidates", "rejected"]].sum())


if __name__ == "__main__":
    main()
