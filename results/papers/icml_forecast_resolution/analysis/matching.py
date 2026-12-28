"""Lower bound with a permutation constraint at each possible anchor time."""

import ctypes
import itertools
from concurrent.futures import ThreadPoolExecutor
from zlib import crc32

import numpy as np
import pandas as pd
from bands import forecasts, minimax
from benchmark import inputs
from distortion import profiles, worst
from intervals import relax
from operations import HERE, LEVELS, assign
from preservation import dynamic, lib
from public_inputs import tasks
from scipy.optimize import linear_sum_assignment
from streams import hospital

ptr = np.ctypeslib.ndpointer(np.float64, flags="C_CONTIGUOUS")
lib.conditional.argtypes = [ctypes.c_int] * 3 + [ptr] * 3
lib.conditional.restype = None


def conditional(x, q):
    b, m, t = x.shape
    out = np.zeros((b, t, m, m))

    def cast(v):
        return np.ascontiguousarray(v.transpose(0, 2, 1), float)

    lib.conditional(b, t, m, cast(x), cast(q), out)
    return out


def certificate(x, q):
    b, m, t = x.shape
    out = []
    for i in range(0, b, 24):
        a = conditional(x[i : i + 24], q[i : i + 24])
        f = a.reshape(-1, m, m)
        k = np.stack([linear_sum_assignment(c)[1] for c in f])
        values = np.take_along_axis(f, k[..., None], axis=2).mean((1, 2))
        out.append(values.reshape(-1, t).max(1))
    d = np.concatenate(out)
    np.testing.assert_array_less(dynamic(x[:1], q[:1]).mean(1), d[:1] + 1.0e-9)
    assert np.all(d <= worst(assign(x, q) - x).mean(1) + 1.0e-8)
    return d


def check():
    rng = np.random.default_rng(59)
    for m, t in [(3, 4), (2, 5), (4, 3)]:
        x = rng.integers(10, size=(30, m, t)).astype(float)
        q = np.sort(rng.integers(10, size=(30, m, t)), axis=1).astype(float)
        c = conditional(x, q)
        brute = np.full_like(c, np.inf)
        for k in itertools.product(range(m), repeat=t):
            v = worst(q[:, list(k), np.arange(t)][:, None] - x)
            for j, h in enumerate(k):
                brute[:, j, :, h] = np.minimum(brute[:, j, :, h], v)
        np.testing.assert_array_equal(c, brute)
        best = np.full(len(x), np.inf)
        for choice in itertools.product(list(itertools.permutations(range(m))), repeat=t):
            v = np.stack([q[:, list(k), j] for j, k in enumerate(choice)], axis=-1)
            best = np.minimum(best, worst(v - x).mean(1))
        assert np.all(certificate(x, q) <= best + 1.0e-10)
    print("90 exhaustive assignments checked", flush=True)


def profile(spec):
    meta, x, y, idx, _ = profiles.data(spec)
    n = meta["native"]
    m = 8
    z = np.sort(x, axis=1)

    def quant(p):
        return (
            np.quantile(x, p, method="averaged_inverted_cdf", axis=1)
            .transpose(1, 0, 2)
            .repeat(10, 0)
        )

    mid = quant((np.arange(m) + 0.5) / m)
    edges = quant(np.arange(m + 1) / m)
    sub = np.stack(
        [
            np.random.default_rng(crc32(meta["series"].encode()) + seed).permuted(
                np.broadcast_to(np.arange(64), idx.shape), axis=1
            )[:, :m]
            for seed in range(10)
        ],
        axis=1,
    )
    orig = np.take_along_axis(x, sub.reshape(len(x), -1, 1), axis=1).reshape(-1, m, n + 1)
    updates = relax(orig, assign(orig, mid), edges[:, :-1], edges[:, 1:])
    v = minimax(orig, updates, edges[:, :-1], edges[:, 1:])[0]
    r = worst(v - orig).mean(1).reshape(-1, 10)
    out = []
    for name, q in [
        ("ecc", z[:, np.arange(1, m + 1) * 64 // (m + 1)].repeat(10, 0)),
        ("rank", mid),
    ]:
        d = certificate(orig, q).reshape(-1, 10)
        out.append(
            dict(
                group=meta["task"],
                grid=name,
                n=len(x),
                proposed=r.mean(),
                bound=d.mean(),
                draws_better=(r < d - 1e-9).sum(),
                cases_better=(r.mean(1) < d.mean(1) - 1e-9).sum(),
                always_better=np.all(r < d - 1e-9, axis=1).sum(),
            )
        )
    return out


def measure(x, q, label):
    v = forecasts(x, q, LEVELS)
    r = worst(v["interval_envelope"] - x).mean(1)
    rows = []
    for name in ["rank", "ecc"]:
        grid = np.sort(v[name], 1)
        d = certificate(x, grid)
        rows.append(dict(group=label, grid=name, n=len(r), cases_better=np.sum(r < d - 1e-9)))
    return rows


def public(task):
    name, fam, x, q, _, _ = inputs(task)
    idx = np.random.default_rng(crc32(name.encode()) + 741).permutation(64)[:32]
    return measure(x[:, idx], q[:, 0], "public")


def clinical(g):
    i = g["subset"]
    return measure(g["path"].clip(min=0), g["q"][i, :48].clip(min=0), "clinical")


if __name__ == "__main__":
    check()
    with ThreadPoolExecutor(max_workers=2) as pool:
        a = pd.DataFrame([r for part in pool.map(profile, profiles.SERIES) for r in part])
        b = a.groupby(["group", "grid"]).sum(numeric_only=True)
        b["ratio"] = b.proposed / b.bound
        print(b.round(5).to_string(), flush=True)
        b.to_csv(HERE / "matching.csv")
        out = [r for rows in pool.map(public, tasks()) for r in rows] + [
            r for rows in pool.map(clinical, hospital()) for r in rows
        ]
        df = pd.DataFrame(out).groupby(["group", "grid"]).sum()
        print(df.to_string())
        df.to_csv(HERE / "matching_pretrained.csv")
