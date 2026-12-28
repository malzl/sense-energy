"""Conditional minimax correction. Outputs stay in the local grid_theory directory."""

import ctypes
import subprocess
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from zlib import crc32

import evaluate
import numpy as np
from benchmark import inputs
from combine_paths import assign, exact
from intervals import limits, relax
from optimality.certificate import pairwise
from public_inputs import tasks
from scipy.ndimage import gaussian_filter1d
from streams import LEVELS, Q13, hospital, quantiles

HERE = Path(__file__).parent


def compile_solver():
    with tempfile.TemporaryDirectory() as d:
        path = str(Path(d) / "env.so")
        subprocess.run(
            [
                "g++",
                "-std=c++17",
                "-O3",
                "-shared",
                "-fPIC",
                str(HERE / "envelope.cpp"),
                "-o",
                path,
            ],
            check=True,
        )
        return ctypes.CDLL(path)


lib = compile_solver()
ptr = np.ctypeslib.ndpointer(np.float64, flags="C_CONTIGUOUS")
lib.envelopes.restype = None
lib.envelopes.argtypes = [ctypes.c_int, ctypes.c_int, ptr, ptr, ptr]


def bound(lower, upper):
    a = lower.copy(order="C")
    b = upper.copy(order="C")
    r = np.zeros(a.shape[:-1])
    lib.envelopes(r.size, a.shape[-1], a, b, r)
    assert np.all(a <= b + 1e-10)
    return a, b, r


def minimax(x, label, lo, hi):
    rank = label.argsort(axis=1, kind="stable").argsort(axis=1)
    lower = np.take_along_axis(lo, rank, axis=1) - x
    upper = np.take_along_axis(hi, rank, axis=1) - x
    a, b, r = bound(lower, upper)
    zero = np.clip(np.zeros_like(a), a, b)
    for z in [zero, 0.5 * (a + b)]:
        assert np.all(z >= lower - 1e-10) and np.all(z <= upper + 1e-10)
        np.testing.assert_allclose(np.max(np.abs(np.diff(z, axis=-1)), axis=-1), r, atol=1e-10)
    return x + zero, x + 0.5 * (a + b)


def assess(x, q, lv, y, fam, name="", dates=None):
    n = x.shape[1]
    lo, hi = limits(q, lv, n)
    mid = quantiles(q, n, lv)
    rank = assign(x, mid)
    pairs = pairwise(x, exact(x, mid), lam=4, sweeps=2)
    bins = relax(x, pairs, lo, hi)
    paths = {
        "native": x,
        "rank": rank,
        "pairs": pairs,
        "interval": bins,
        "relax_rank": relax(x, rank, lo, hi),
        "filter": x + gaussian_filter1d(rank - x, 1.5, axis=-1),
    }
    for method, template in [("rank", x), ("pairs", pairs), ("interval", bins)]:
        paths[method + "_zero"], paths[method + "_mid"] = minimax(x, template, lo, hi)
    if dates is not None:
        paths = {k: v.clip(min=0) for k, v in paths.items()}
    row = dict(n=len(y), name=name, family=fam, metrics={})
    for k, v in paths.items():
        d = evaluate.summary(v, y)
        d["change_distortion"] = np.max(
            np.abs(np.diff(v - paths["native"], axis=-1)), axis=-1
        ).mean(axis=-1)
        row["metrics"][k] = d
    if dates is not None:
        row["dates"] = dates
    return row


def public(task):
    name, fam, x, q, _, y = inputs(task)
    ix = np.random.default_rng(crc32(name.encode()) + 741).permutation(64)[:32]
    return assess(x[:, ix], q[:, 0], LEVELS, y, fam, name)


if __name__ == "__main__":
    evaluate.OUT = HERE
    refs = ["native", "rank", "pairs", "interval", "filter", "relax_rank"]
    with ThreadPoolExecutor(max_workers=2) as pool:
        out = list(pool.map(public, tasks()))
    # Native distortion is exactly zero. Use no score ratios for this diagnostic.
    import pandas as pd

    def report(units, label):
        data = []
        for d in units:
            data.append({k: v.pop("change_distortion").mean() for k, v in d["metrics"].items()})
        a = pd.DataFrame(data)
        (100 * (1 - a.div(a.interval, axis=0))).mean().to_csv(
            HERE / (label + "_distortion.csv"), header=["mean_gain_over_interval"]
        )
        evaluate.report(units, refs, label, details=False)

    report(out, "public")
    full = []
    weather = []
    for g in hospital():
        i = g["subset"]
        args = dict(y=g["y"][i], fam=g["group"], dates=g["dates"][i])
        full.append(assess(g["path"], g["q"][i, :48], LEVELS, **args))
        weather.append(assess(g["path"], g["mixed"][i], Q13, **args))
    report(full, "sense")
    report(weather, "sense_weather")
