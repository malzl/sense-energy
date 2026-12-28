"""Use only supplied quantiles as probability constraints, with unrestricted tails."""

import ctypes
import subprocess
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
from pilot import HERE, LEVELS, Q13, cp, empirical, hospital, public, ramps


def build():
    with tempfile.TemporaryDirectory() as tmp:
        target = Path(tmp) / "intervals.so"
        subprocess.run(
            [
                "g++",
                "-std=c++17",
                "-O3",
                "-fPIC",
                "-shared",
                str(HERE / "intervals.cpp"),
                "-o",
                str(target),
            ],
            check=True,
        )
        lib = ctypes.CDLL(str(target))
    integer = ctypes.c_int
    values = np.ctypeslib.ndpointer(np.float64, flags="C_CONTIGUOUS")
    counts = np.ctypeslib.ndpointer(np.int32, flags="C_CONTIGUOUS")
    lib.project.argtypes = [
        integer,
        integer,
        integer,
        integer,
        values,
        values,
        values,
        counts,
        values,
    ]
    lib.project.restype = None
    lib.bounds.argtypes = [integer, integer, values, values, integer, values, counts, counts]
    lib.bounds.restype = None
    return lib


LIB = build()


def cells(q, levels, nonnegative, n=20):
    k = levels * n
    selected = np.isclose(k, k.round())
    idx = np.r_[0, k[selected].round().astype(int), n]
    z = np.concatenate(
        (
            np.full_like(q[..., :1], 0.0 if nonnegative else -np.inf),
            q[..., selected],
            np.full_like(q[..., :1], np.inf),
        ),
        axis=-1,
    )
    assert (np.diff(z, axis=-1) >= 0).all()
    return tuple(np.repeat(v, np.diff(idx), axis=-1) for v in (z[..., :-1], z[..., 1:]))


def clip(lo, hi, x):
    b, t, n = lo.shape
    assert hi.shape == lo.shape and (hi >= lo).all()
    assert (lo[:, :, 1:] >= lo[:, :, :-1]).all() and (hi[:, :, 1:] >= hi[:, :, :-1]).all()
    assert (np.diff(x, axis=1) >= 0).all() and x.shape[0] == b
    h = x.shape[1]
    cuts = np.unique(np.r_[np.arange(n + 1) * h, np.arange(h + 1) * n])
    mid = (cuts[:-1] + cuts[1:]) * 0.5
    i = (mid / n).astype(int)
    j = 1 + (mid / h).astype(np.int32)
    w = np.diff(cuts) / (n * h)
    z = np.ascontiguousarray(x[:, i], float)
    out = np.empty_like(z)
    LIB.project(
        b, t, n, len(i), np.ascontiguousarray(lo, float), np.ascontiguousarray(hi, float), z, j, out
    )
    assert (np.diff(out, axis=-1) >= -1.0e-10).all() and np.isfinite(out).all()
    return z, out, w


def evaluate(g):
    ix = g["subset"]
    n = g["path"].shape[1]
    b, h = g["y"][ix].shape
    clinical = g["source"] == "SENSE"
    y = ramps(g["y"][ix, :, None])
    x = g["path"].transpose(0, 2, 1)
    raw = ramps(x.clip(min=0) if clinical else x)
    variants = {"Base": (g["q"][ix, :h], LEVELS)}
    if clinical:
        variants["Temperature"] = (g["mixed"][ix], Q13)
    metrics = {"PathFM": {}}
    diagnostics = []
    for target, r in raw.items():
        metrics["PathFM"][target] = empirical(r, y[target][..., 0]).mean(1)
    for name, (q, levels) in variants.items():
        lo, hi = cells(q, levels, clinical)
        for target, r in raw.items():
            inputs = [
                np.stack((v[:, :-1, :], v[:, 1:, :]), axis=2).reshape(-1, 2, lo.shape[-1])
                if target == "adjacent"
                else v
                for v in (lo, hi)
            ]
            z, a, w = clip(*inputs, r.reshape(-1, n))

            def crps(s):
                return (
                    ((np.abs(s - y[target].reshape(-1, 1)) - s * (2 * w.cumsum() - w - 1)) * w)
                    .sum(1)
                    .reshape(len(x), -1)
                    .mean(1)
                )

            ref = metrics["PathFM"][target]
            np.testing.assert_allclose(crps(z), ref, atol=1.0e-9)
            metrics.setdefault(name + " projected", {})[target] = crps(a)
            diagnostics.append(
                dict(
                    variant=name,
                    target=target,
                    domains=1,
                    cases=b,
                    changed=(np.abs(a - z) > 1.0e-10).any(-1).mean(),
                    mass=((np.abs(a - z) > 1.0e-10) @ w).mean(),
                )
            )
    return dict(
        name=g["name"],
        source=g["source"] + "_bands",
        group=g["group"],
        draws=n,
        dates=g["dates"][ix],
        metrics=metrics,
    ), diagnostics


def run(stream):
    data = []
    diag = []
    for i, g in enumerate(stream()):
        if i % 20 == 0:
            print(g["source"], i, flush=True)
        row, extra = evaluate(g)
        data.append(row)
        diag.extend(extra)
    src = data[0]["source"]
    cp.HERE = HERE
    cp.report(data)
    df = pd.DataFrame(diag)
    summary = df.groupby(["variant", "target"], sort=False).agg(
        {k: ("sum" if k in ["cases", "domains"] else "mean") for k in df.columns[2:]}
    )
    summary.to_csv(HERE / (src + "_diagnostics.csv"), float_format="%.8f")
    print(summary.round(4).to_string(), flush=True)


if __name__ == "__main__":
    run(public)
    run(hospital)
