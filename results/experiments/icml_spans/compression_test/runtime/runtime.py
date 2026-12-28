"""One-thread native benchmark. Run with python -B runtime.py [nhs redset].

Requires g++ and the original local panels. Optional FEV_CACHE points at
the directory containing redset/5T. No data downloads or per-case outputs.
The shared library is compiled into a temporary directory here, then deleted.
The default uses a fused prefix/suffix pass. Set TWO_PASS=1 to locate the
first and last maximum separately after constructing the two arrays.
Timings are medians, minima and maxima of per-case means in nine warmed
passes, alternating method order. Query = total minus construction,
including clock overhead, threshold clipping, means up to a common factor
of 28 and optimal-start search. Scores, ties and span counts are checked
separately. Input reads, compilation and numerical validation are untimed.

Reproduce in a fresh copy without the three aggregate CSVs. The main
fused_nhs_redset.csv run uses CPU 6 (if available). The second fused run
reverses panel order and changes the CPU. runtime_nhs_redset.csv is a
pilot that identified maxima after precomputation, reproduced by selecting
the TWO_PASS build. For the primary comparison use the faster fused pass.

    taskset -c 6 python -B runtime.py nhs redset
    taskset -c 18 python -B runtime.py redset nhs
    TWO_PASS=1 taskset -c 6 python -B runtime.py nhs redset

The three capacities are 5%, 10%, 20%, crossed with 2, 4 and 6 hours.
The dense run crosses 1% through 20% with every duration up to six hours
on a random sample without replacement. Both methods use all 28 profiles
without deduplication. No serialisation or disk access is timed. These
CPU measurements are descriptive and depend on compiler and host load.
"""

import ctypes
import os
import platform
import subprocess
import sys
import tempfile
from pathlib import Path

os.environ.update(OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")
import numpy as np
import pandas as pd
import pyarrow as pa

HERE = Path(__file__).resolve().parent
BASE = HERE.parents[1]
sys.path.insert(0, str(BASE / "routes/coverage"))
from extra import panel  # noqa: E402

REPEATS = 9
SEED = 413


def benchmark(lib, domain):
    if domain == "nhs":
        raw = np.load(BASE / "local/nhs/test/daily.npy", mmap_mode="r")
        assert raw.shape == (21240, 28, 48)
        expected = 2172745
    else:
        assert domain == "redset"
        _, _, raw = panel("fev_redset_5T")
        assert raw.shape == (1180, 28, 288)
        expected = 40640
    t = raw.shape[-1]
    assert np.isfinite(raw).all() and (raw >= 0.0).all()
    rng = np.random.default_rng(SEED)
    rows = []
    for c in [3, 20]:
        n = len(raw) if c == 3 else min(len(raw), 1024 if t == 48 else 128)
        ids = rng.choice(len(raw), n, replace=False)
        x = np.ascontiguousarray(raw[ids], dtype=np.float64)

        def run(method, x=x, n=n, c=c):
            result = np.zeros(4, dtype=np.float64)
            lib.bench(
                t,
                c,
                method,
                x.ctypes.data_as(ctypes.c_void_p),
                n,
                result.ctypes.data_as(ctypes.c_void_p),
            )
            return result

        triples, err, mismatches, n_values = run(0)
        print(
            domain,
            c,
            "triples, max error, differing membership of optimal starts, values per origin:",
            triples,
            err,
            mismatches,
            n_values,
            flush=True,
        )
        assert err < 1e-12 and mismatches == 0
        if c == 3:
            assert int(triples) == expected
        samples = {i: [] for i in [1, 2]}
        for i in [1, 2]:
            run(i)
        for rep in range(REPEATS):
            for i in [1, 2] if rep % 2 == 0 else [2, 1]:
                samples[i].append(run(i))
        np.testing.assert_allclose(
            np.array(samples[1])[:, 3], np.array(samples[2])[:, 3], rtol=1.0e-12
        )
        for i, method in enumerate(["prefix_suffix", "spans"], start=1):
            values = np.array(samples[i])
            row = {
                "domain": domain,
                "T": t,
                "ensemble": 28,
                "cases": n,
                "capacities": c,
                "widths": 3 if c == 3 else t // 4,
                "values_per_case": int(n_values),
                "method": method,
                "replicates": REPEATS,
                "spans": int(triples),
                "max_abs_error": err,
                "disagreeing_starts": int(mismatches),
            }
            for j, name in enumerate(["build", "query", "total"]):
                for tag, p in [("median", 0.5), ("min", 0.0), ("max", 1.0)]:
                    row[f"{name}_{tag}_us"] = np.quantile(values[:, j], p)
            rows.append(row)
            print(
                domain,
                c,
                method,
                "median us/build,query,total",
                np.median(values[:, :3], axis=0),
                flush=True,
            )
    return rows


if __name__ == "__main__":
    pa.set_cpu_count(1)
    pa.set_io_thread_count(1)
    cpus = sorted(os.sched_getaffinity(0))
    os.sched_setaffinity(0, {cpus[6 % len(cpus)]})
    args = sys.argv[1:] or ["nhs", "redset"]
    flags = ["-O3", "-march=native", "-std=c++17", "-shared", "-fPIC", "-Wall", "-Wextra"]
    two_pass = os.environ.get("TWO_PASS") == "1"
    if two_pass:
        flags.append("-DTWO_PASS")
    cpu = next(
        line.split(":", 1)[1].strip()
        for line in Path("/proc/cpuinfo").read_text().splitlines()
        if line.startswith("model name")
    )
    compiler = subprocess.check_output(["g++", "-dumpfullversion"], text=True).strip()
    with tempfile.TemporaryDirectory(dir=HERE) as tmp:
        target = Path(tmp) / "runtime.so"
        subprocess.run(
            ["g++", *flags, str(HERE / "runtime.cpp"), "-o", str(target)],
            check=True,
            env={**os.environ, "TMPDIR": tmp},
        )
        library = ctypes.CDLL(str(target))
        library.bench.argtypes = [ctypes.c_int] * 3 + [
            ctypes.c_void_p,
            ctypes.c_int,
            ctypes.c_void_p,
        ]
        library.bench.restype = None
        out = pd.DataFrame([r for domain in args for r in benchmark(library, domain)])
    out = out.assign(
        cpu=cpu, compiler="g++ " + compiler, flags=" ".join(flags), threads=1, os=platform.system()
    )
    prefix = "runtime_" if two_pass else "fused_"
    out.to_csv(HERE / (prefix + "_".join(args) + ".csv"), mode="x", index=False)
