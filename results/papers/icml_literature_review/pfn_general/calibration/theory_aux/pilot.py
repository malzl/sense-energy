"""Sharp one-threshold transport bounds. Only aggregate comparisons leave memory."""

import ctypes
import subprocess
import sys
import tempfile
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))
import combine_paths as cp
from streams import LEVELS, Q13, hospital, public, quantiles


def build():
    with tempfile.TemporaryDirectory() as tmp:
        target = Path(tmp) / "bounds.so"
        subprocess.run(
            [
                "g++",
                "-std=c++17",
                "-O3",
                "-fPIC",
                "-shared",
                str(HERE / "bounds.cpp"),
                "-o",
                str(target),
            ],
            check=True,
        )
        lib = ctypes.CDLL(str(target))
    integer = ctypes.c_int
    values = np.ctypeslib.ndpointer(np.float64, flags="C_CONTIGUOUS")
    counts = np.ctypeslib.ndpointer(np.int32, flags="C_CONTIGUOUS")
    lib.project.argtypes = [integer, integer, integer, values, values, values]
    lib.project.restype = None
    lib.bounds.argtypes = [integer, integer, values, integer, values, counts, counts]
    lib.bounds.restype = None
    return lib


LIB = build()


def project(q, x):
    """q shape [B,T,N], x shape [B,N]. Both sorted over members."""
    b, t, n = q.shape
    assert x.shape == (b, n) and t >= 2 and n >= 1
    assert (np.diff(q, axis=-1) >= 0).all() and (np.diff(x, axis=-1) >= 0).all()
    assert np.isfinite(q).all() and np.isfinite(x).all()
    y = np.empty_like(x, dtype=float, order="C")
    LIB.project(b, t, n, np.ascontiguousarray(q, float), np.ascontiguousarray(x, float), y)
    assert (np.diff(y, axis=-1) >= 0).all()
    return y


def empirical(x, y):
    # x [B,T,N], y [B,T]
    return cp.crps(x.swapaxes(1, 2), y)


def strength(a, b):
    # Integral of the squared CDF difference, per case and target.
    n = a.shape[-1]
    stacked = np.concatenate([a, b], -1)
    w = np.r_[np.ones(n), -np.ones(n)] / n
    order = stacked.argsort(-1)
    gap = np.diff(np.sort(stacked, axis=-1), axis=-1)
    return (np.cumsum(w[order], axis=-1)[..., :-1] ** 2 * gap).sum(-1)


def ramps(x):
    d = np.abs(np.diff(x, axis=1))
    return dict(adjacent=np.sort(d, -1), largest=np.sort(d.max(1, keepdims=True), -1))


def evaluate(g):
    ix = g["subset"]
    n = g["path"].shape[1]
    b, h = g["y"][ix].shape
    hospital = g["source"] == "SENSE"
    y = ramps(g["y"][ix, :, None])
    x = g["path"].transpose(0, 2, 1)
    raw = ramps(x.clip(min=0) if hospital else x)
    q = g["q"][ix, :h]
    full = quantiles(q, n).transpose(0, 2, 1)
    trimmed = full.clip(
        min=q[..., np.argmin(np.abs(LEVELS - 0.05)), None],
        max=q[..., np.argmin(np.abs(LEVELS - 0.95)), None],
    )
    variants = {"Full": full, "Trimmed": trimmed}
    if hospital:
        variants["Temperature"] = quantiles(g["mixed"][ix], n, Q13).transpose(0, 2, 1)
    metrics = {"PathFM": {}}
    diagnostics = []
    for target, r in raw.items():
        metrics["PathFM"][target] = empirical(r, y[target][..., 0]).mean(1)
    for name, q in variants.items():
        if hospital:
            q = q.clip(min=0)
        exact = cp.exact(g["path"], q.transpose(0, 2, 1)).transpose(0, 2, 1)
        ordinary = cp.assign(g["path"], q.transpose(0, 2, 1)).transpose(0, 2, 1)
        for label, z in [("ranks", ordinary), ("assignment", exact)]:
            scores = ramps(z)
            metrics[f"{name} {label}"] = {
                k: empirical(a, y[k][..., 0]).mean(1) for k, a in scores.items()
            }
        for target, r in raw.items():
            shape = r.shape
            inputs = (
                np.stack((q[:, :-1, :], q[:, 1:, :]), axis=2).reshape(-1, 2, n)
                if target == "adjacent"
                else q
            )
            start = perf_counter()
            z = project(inputs, r.reshape(-1, n)).reshape(shape)
            dt = perf_counter() - start
            score = empirical(z, y[target][..., 0]).mean(1)
            metrics.setdefault(name + " projected", {})[target] = score
            gap = strength(r, z).mean(1)
            ref = metrics["PathFM"][target]
            diagnostics.append(
                dict(
                    variant=name,
                    target=target,
                    domains=1,
                    cases=b,
                    changed=(r != z).any(-1).mean(),
                    members=(r != z).mean(),
                    above=(r > z).mean(),
                    below=(r < z).mean(),
                    bound_over_ref=gap.mean() / ref.mean(),
                    seconds=dt,
                )
            )
    return dict(
        name=g["name"],
        source=g["source"],
        group=g["group"],
        draws=n,
        dates=g["dates"][ix],
        metrics=metrics,
    ), diagnostics


def run(stream):
    start = perf_counter()
    data = []
    diag = []
    for i, g in enumerate(stream()):
        if i % 10 == 0:
            print(g["source"], i, round(perf_counter() - start, 1), flush=True)
        row, extra = evaluate(g)
        data.append(row)
        diag.extend(extra)
    src = data[0]["source"]
    cp.HERE = HERE
    cp.report(data)
    df = pd.DataFrame(diag)
    summary = df.groupby(["variant", "target"], sort=False).agg(
        {k: ("sum" if k in ["cases", "domains", "seconds"] else "mean") for k in df.columns[2:]}
    )
    summary.to_csv(HERE / (src + "_diagnostics.csv"), float_format="%.8f")
    print(summary.round(4).to_string(), flush=True)


if __name__ == "__main__":
    run(public)
    run(hospital)
