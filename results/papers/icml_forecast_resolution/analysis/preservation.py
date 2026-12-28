"""Independent distortion bounds for the original public and SENSE samples."""

import ctypes
import subprocess
from concurrent.futures import ThreadPoolExecutor
from tempfile import TemporaryDirectory
from zlib import crc32

import numpy as np
import pandas as pd
from bands import forecasts
from benchmark import inputs
from distortion import lower, worst
from operations import HERE, LEVELS
from public_inputs import tasks
from streams import hospital


def load():
    with TemporaryDirectory() as d:
        path = d + "/bound.so"
        subprocess.run(
            [
                "g++",
                "-std=c++17",
                "-O3",
                "-march=native",
                "-shared",
                "-fPIC",
                str(HERE / "preservation.cpp"),
                "-o",
                path,
            ],
            check=True,
        )
        mod = ctypes.CDLL(path)
    arr = np.ctypeslib.ndpointer(np.float64, flags="C_CONTIGUOUS")
    mod.distortion.argtypes = [ctypes.c_int] * 3 + [arr] * 3
    mod.distortion.restype = None
    return mod


lib = load()


def dynamic(x, q):
    b, m, t = x.shape
    out = np.empty((b, m))

    def cast(v):
        return np.ascontiguousarray(v.transpose(0, 2, 1), float)

    lib.distortion(b, t, m, cast(x), cast(q), out)
    return out


def measure(x, q, label):
    v = forecasts(x, q, LEVELS)
    r = worst(v["interval_envelope"] - x)
    rows = []
    for name in ["rank", "ecc"]:
        grid = np.sort(v[name], 1)
        d = dynamic(x, grid)
        np.testing.assert_allclose(d[:1], lower(x[:1], grid[:1]), rtol=1.0e-9, atol=1.0e-10)
        assert np.all(worst(v[name] - x) >= d - 1.0e-10)
        rows.append(
            dict(
                group=label,
                grid=name,
                cases=len(r),
                members=r.size,
                cases_better=np.sum(r.mean(1) < d.mean(1) - 1e-9),
                paths_better=np.sum(r < d - 1e-9),
                mean_better=int(r.mean() < d.mean() - 1.0e-9),
            )
        )
    return rows


def public(task):
    name, fam, x, q, _, _ = inputs(task)
    idx = np.random.default_rng(crc32(name.encode()) + 741).permutation(64)[:32]
    return measure(x[:, idx], q[:, 0], "public")


def clinical(g):
    i = g["subset"]
    return measure(g["path"].clip(min=0), g["q"][i, :48].clip(min=0), "clinical")


if __name__ == "__main__":
    with ThreadPoolExecutor(max_workers=3) as pool:
        out = [r for rows in pool.map(public, tasks()) for r in rows] + [
            r for rows in pool.map(clinical, hospital()) for r in rows
        ]
    df = pd.DataFrame(out).groupby(["group", "grid"]).sum()
    print(df.to_string())
    df.to_csv(HERE / "preservation.csv")
