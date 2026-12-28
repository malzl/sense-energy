"""Lower bound for any permutation against the complete historical forecast."""

import ctypes
import itertools
import subprocess
import tempfile
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd
from frequency import empirical
from operations import HERE
from replication import profiles


def build():
    with tempfile.TemporaryDirectory() as tmp:
        path = tmp + "/libattainable.so"
        subprocess.run(
            [
                "g++",
                "-std=c++17",
                "-O3",
                "-fPIC",
                "-shared",
                str(HERE / "attainable.cpp"),
                "-o",
                path,
            ],
            check=True,
        )
        lib = ctypes.CDLL(path)
    a = np.ctypeslib.ndpointer(np.float64, flags="C_CONTIGUOUS")
    lib.compute.argtypes = [ctypes.c_int] * 3 + [a, a]
    lib.compute.restype = None
    return lib


LIB = build()


def floor(z):
    v = np.ascontiguousarray(np.sort(z, axis=1).transpose(0, 2, 1), float)
    b, t, m = v.shape
    out = np.empty((b, m))
    LIB.compute(b, t, m, v, out)
    assert np.all(np.diff(out, axis=1) >= 0)
    return out


def largest(z):
    return np.max(np.abs(np.diff(z, axis=-1)), axis=-1)


def check():
    rng = np.random.default_rng(413)
    for m, t in [(3, 4), (4, 3), (2, 5)]:
        a = rng.integers(0, 15, size=(50, m, t)).astype(float)
        allp = list(itertools.permutations(range(m)))
        exact = np.full(a.shape[:2], np.inf)
        for ps in itertools.product(allp, repeat=t - 1):
            v = np.stack([a[:, :, 0]] + [a[:, list(p), j + 1] for j, p in enumerate(ps)], axis=-1)
            exact = np.minimum(exact, np.sort(largest(v), axis=1))
        np.testing.assert_array_equal(exact, floor(a))
    print("150 exhaustive instances passed", flush=True)


def experiment(spec):
    meta, x, y, idx, _ = profiles.data(spec)
    m = 8
    rows = []
    for n in (4, 12, 24, 48, meta["native"]):
        every = meta["native"] // n
        src = x[..., ::every].copy()
        obs = largest(y[..., ::every])
        rates = largest(src)
        mid = np.quantile(rates, (np.arange(m) + 0.5) / m, method="averaged_inverted_cdf", axis=1).T
        paths = empirical(src, m, idx)

        def risk(v):
            return profiles.score(v, obs, rates)[1]

        for name in ["rank", "ecc"]:
            z = paths[name]
            b = floor(z)
            assert np.all(np.sort(largest(z), axis=1) >= b - 1e-10)
            optimistic = risk(np.maximum(b, mid))
            assert np.all(optimistic <= risk(largest(z)) + 1.0e-10)
            rows.append(
                dict(
                    group=meta["task"],
                    series=meta["series"],
                    N=n,
                    grid=name,
                    affected=np.mean(np.any(b > mid + 1e-9, axis=1)),
                    lower=optimistic.mean(),
                    direct=risk(mid).mean(),
                    rank=risk(largest(z)).mean(),
                    interval=risk(largest(paths["interval_envelope"])).mean(),
                    raw=risk(largest(paths["native"])).mean(),
                    beat=np.mean(risk(largest(paths["interval_envelope"])) < optimistic - 1e-9),
                )
            )
    return rows


if __name__ == "__main__":
    check()
    with ThreadPoolExecutor(max_workers=4) as pool:
        a = pd.DataFrame([r for result in pool.map(experiment, profiles.SERIES) for r in result])
    a.to_csv(HERE / "attainable.csv", index=False, float_format="%.10g")
    t = a.query("N>=96").groupby(["group", "grid"]).mean(numeric_only=True)
    t["ratio"] = t.interval / t.lower
    print(t.round(5).to_string())
