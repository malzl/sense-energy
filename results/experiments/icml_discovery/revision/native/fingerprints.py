"""Generate deterministic array fingerprints for auditing forecasts of public demand."""

import argparse
import csv
import hashlib
from pathlib import Path

import numpy as np


def record(x):
    return hashlib.sha256(np.ascontiguousarray(x)).hexdigest()


def export(paths, inputs, dest):
    with open(dest, "w") as out:
        writer = csv.writer(out)
        writer.writerow(
            [
                "task",
                "part",
                "n",
                "context_float64_sha256",
                "context_float32_sha256",
                "forecast_float32_sha256",
            ]
        )
        for f in sorted(paths.glob("*_pathfm.npy")):
            key = f.stem.removesuffix("_pathfm")
            t, part = key.rsplit("_", 1)
            if t == "sites":
                continue
            folder = inputs.get(t, paths)
            with np.load(folder / f"{key}_contexts.npz") as a:
                raw = a["context"].astype("<f8")
            v = np.load(f, mmap_mode="r")
            assert v.dtype == "<f4" and v.shape == (len(raw), 112, 168)
            writer.writerow([t, part, len(raw), record(raw), record(raw.astype("<f4")), record(v)])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("paths", type=Path)
    p.add_argument("dest", type=Path)
    p.add_argument("--ontario", type=Path)
    p.add_argument("--brazil", type=Path)
    a = p.parse_args()
    export(a.paths, dict(ontario=a.ontario, brazil=a.brazil), a.dest)
