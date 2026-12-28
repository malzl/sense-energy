"""Reconstruct forecasts from the fixed daily query archive. CPU only.
Run from any directory with the project Python. Only aggregated tables are saved.
"""

import ctypes
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parents[3]
ROOT = PROJECT / "results/experiments"
V2 = ROOT / "hospital_forecast_v2"
EX = ROOT / "icml_scout/tomography"
CACHE = EX / "cache"
sys.path.insert(0, str(PROJECT / "code/scripts/icml_scout"))
from tomo_lib import margin_draws

N = 64
T = 48
threads = int(os.environ.get("RECON_THREADS", "18"))


def kernel():
    with tempfile.TemporaryDirectory() as d:
        lib = Path(d) / "paths.so"
        subprocess.run(
            [
                "g++",
                "-shared",
                "-fPIC",
                "-fopenmp",
                "-O3",
                "-std=c++17",
                "-march=native",
                "-fno-math-errno",
                str(HERE / "reconcile.cpp"),
                "-o",
                str(lib),
            ],
            check=True,
        )
        so = ctypes.CDLL(str(lib))
    fint = ctypes.c_int
    fp = np.ctypeslib.ndpointer(np.float32, flags="C_CONTIGUOUS")
    ip = np.ctypeslib.ndpointer(np.int32, flags="C_CONTIGUOUS")
    so.solve.argtypes = [fint, fint, ip, fp, fp, fp, fp, fp, fint, fint, ctypes.c_float]
    so.solve.restype = None
    so.verify.argtypes = [fp, fp, fp]
    so.verify.restype = ctypes.c_float
    r = np.random.default_rng(413)
    for h in range(250):
        z = r.normal(size=64).astype("f")
        if h % 2:
            z = z.round(1)
        q = np.sort(r.normal(size=64)).astype("f")
        residual = np.zeros_like(z)
        s = so.verify(z, q, residual)
        assert np.allclose(np.sort(z - residual), q, atol=2e-6)
        np.testing.assert_allclose(s, np.sum((np.sort(z) - q) ** 2), rtol=2e-5)
    return so


def array(x):
    return np.ascontiguousarray(x, dtype="f")


def match(z, target, mask, e, step_weight):
    b = len(z)
    out = np.empty_like(z)
    lc = np.zeros((b, 2), dtype="f")
    so.solve(b, len(mask), mask, z, target, e, out, lc, 300, threads, step_weight)
    assert np.isfinite(out).all()
    return out, lc


def draws(q, p):
    return array(margin_draws(q, p, N).transpose(0, 2, 1))


def reconstruct(label, c, scale, which, step_weight=1.0):
    d = CACHE / label
    q = np.zeros((len(c), T, 103), "f")
    heads = np.zeros((len(c), 3, 25), "f")
    pred = np.full((len(c), N, T), np.nan, "f")
    lc = np.full((len(c), 2), np.nan, "f")
    start = time.monotonic()
    rng = np.random.default_rng(941)
    total = 0
    for part in sorted(d.glob("part_*.npz")):
        offset = int(part.stem.split("_")[-1])
        with np.load(part) as pack:
            x = pack["q"]
            ag = pack["agg"]
        loc = np.arange(len(x)) + offset
        q[loc] = x
        heads[loc] = ag[:, daily]
        rows = loc[which[loc]]
        for j in range(0, len(rows), 288):
            ids = rows[j : j + 288]
            z = draws(q[ids] / scale[ids, None, None], levels)
            a = ag[ids - offset][:, used] / scale[ids, None, None, None]
            tar = draws(a.reshape(len(ids), -1, 25), al)
            eps = rng.standard_normal(z.shape, dtype="f")
            ans, loss = match(z, tar, masks, eps, step_weight)
            pred[ids] = ans.transpose(0, 2, 1) * scale[ids, None, None]
            lc[ids] = loss
            total += len(ids)
        if len(rows):
            print(
                label,
                total,
                "of",
                sum(which),
                "time",
                round(time.monotonic() - start, 1),
                flush=True,
            )
    assert np.isfinite(pred[which]).all()
    print(
        "median final to initial discrepancy ratio",
        np.median(lc[which, 1] / lc[which, 0]),
        flush=True,
    )
    return q, heads, pred


if __name__ == "__main__":
    so = kernel()
    d = CACHE / "base_c8192_test"
    td = CACHE / "base_c8192_test_trust"
    cases = pd.read_parquet(d / "cases.parquet")
    trusts = pd.read_parquet(td / "cases.parquet")
    roster = pd.read_csv(V2 / "roster.csv").set_index("j")
    levels = np.load(d / "levels.npy")
    al = np.load(d / "agg_levels.npy")
    meta = pd.read_csv(d / "masks.csv")
    used = np.flatnonzero(~meta.kind.str.startswith("held"))
    daily = np.flatnonzero(meta["size"] == T).item()
    masks = np.ascontiguousarray(np.load(d / "masks.npy")[used], dtype="i")
    assert (np.load(td / "masks.npy")[used] == masks).all()
    scale = roster.scale_kwh.to_numpy()
    keys = {(r.j, r.day): r.Index for r in cases.itertuples()}
    day_ok = ~trusts.day.isin(cases[cases.clock_change].day)
    group = {
        r.Index: np.array([keys[j, r.day] for j in r.members]) for r in trusts[day_ok].itertuples()
    }
    subset = np.zeros(len(cases), bool)
    subset[np.concatenate(list(group.values()))] = True
    assert (cases.observed[subset] == 48).all()
    ts = np.array([scale[v].sum() for v in trusts.members])
    ss = cases.j.map(roster.scale_kwh).to_numpy()
    if "--bench" in sys.argv:
        day_ok.iloc[200:] = False
    tq, th, tp = reconstruct("base_c8192_test_trust", trusts, ts, day_ok.to_numpy())
    if "--bench" in sys.argv:
        sys.exit()
    sq, sh, sp = reconstruct("base_c8192_test", cases, ss, subset)
    with np.load(V2 / "panel.npz") as data:
        raw = data["y"]
    obs = raw[cases["first"].to_numpy()[:, None] + np.arange(48), cases.j.to_numpy()[:, None]]
    print("Ready to evaluate", flush=True)
    sys.path.insert(0, str(HERE))
    from evaluate import analyse

    analyse(globals())
