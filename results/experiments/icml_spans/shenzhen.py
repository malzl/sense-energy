"""Check the frozen Shenzhen histories against the earlier T-GCN release, then refit."""

import hashlib
import os
import sys
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from fev_peaks import read, run_experiment, source

URL = "https://raw.githubusercontent.com/lehaifeng/T-GCN/376f0e2a5575eaeb77c0171e5df1b8cd0299d341/T-GCN/T-GCN-PyTorch/data/sz_speed.csv"
SHA = "7f1b02a73c7ab2af75565e7922db246bed301da220121e02f324631ab263814e"


def check():
    task = "SZ_TAXI_15T"
    items, first, windows = read(task)
    root = Path(os.environ.get("FEV_CACHE", ".cache/fev-peaks"))
    file = root / "sz_speed.csv"
    if not file.exists():
        with urllib.request.urlopen(URL) as r:
            buf = r.read()
        assert hashlib.sha256(buf).hexdigest() == SHA
        file.write_bytes(buf)
    assert hashlib.sha256(file.read_bytes()).hexdigest() == SHA
    raw = pd.read_csv(file, dtype="float32")
    ids = sorted(str(k) for k in pq.read_table(source(task), columns=["id"])["id"].to_pylist())
    x = raw[ids].to_numpy(dtype=float).T.copy()
    y = np.stack([a.ravel() for a, _ in items])
    assert x.shape == y.shape == (156, 2976)
    np.testing.assert_array_equal(x[x > 0], y[x > 0])
    assert (y[x == 0] > 0).all()
    omitted = matches = 0
    for a, b in zip(x, y, strict=True):
        for i in range(len(a) - windows * 96, len(a), 96):
            if a[i - 1] != 0:
                continue
            omitted += 1
            prev = np.flatnonzero(a[:i] > 0)[-1]
            following = np.flatnonzero(a[i : i + 96] > 0)
            if len(following):
                nex = i + following[0]
                interp = a[prev] + (a[nex] - a[prev]) * (i - 1 - prev) / (nex - prev)
                matches += int(np.isclose(interp, b[i - 1], rtol=1e-5, atol=1e-6))
    print("Zero last inputs, consistent with two-sided interpolation", omitted, matches, flush=True)
    assert (omitted, matches) == (397, 388)
    # Keep the original zero codes as supplied for both fitting and evaluation.
    # This sensitivity does not assume that zero was a measured speed.
    raw_items = [(a.reshape(-1, 96), dates) for a, (_, dates) in zip(x, items, strict=True)]
    return raw_items, first, windows


if __name__ == "__main__":
    os.environ["SPANS_SLOTS"] = "96"
    inputs = check()
    if "--verify" not in sys.argv:
        import torch

        torch.set_num_threads(3)
        torch.set_num_interop_threads(1)
        run_experiment("shenzhen_source", inputs)
