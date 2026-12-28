"""Matched controls for trajectory revision, with and without quantile stratification."""

import os

for key in ["OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"]:
    os.environ[key] = "1"
os.environ["CUDA_VISIBLE_DEVICES"] = ""
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from zlib import crc32

import numpy as np
import pandas as pd
from scipy.linalg import solve_banded
from scipy.ndimage import gaussian_filter1d
from scipy.special import ndtr

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent), str(HERE.parent.parent)]
import evaluate as ev
from benchmark import inputs
from combine_paths import assign, crps, exact
from intervals import limits, project, relax
from optimality.certificate import pairwise
from public_inputs import tasks
from streams import LEVELS, Q13, hospital, quantiles


def at(raw, levels, p):
    # Evaluate each forecast quantile function, constant tails.
    rv = raw.swapaxes(1, 2)
    k = (np.searchsorted(levels, p) - 1).clip(0, len(levels) - 2)
    a = ((p - levels[k]) / (levels[k + 1] - levels[k])).clip(0, 1)
    return (1 - a) * np.take_along_axis(rv, k, axis=1) + a * np.take_along_axis(rv, k + 1, axis=1)


def dual(correction, template):
    # Return correction times the symmetric root of the template correlation.
    # Work with the smaller Gram matrix to handle horizons greater than m.
    z = template - template.mean(axis=1, keepdims=True)
    s = np.linalg.norm(z, axis=1, keepdims=True)
    z = z / np.where(s > 0, s, 1.0)
    _, d, v = np.linalg.svd(z, full_matrices=False)
    return ((correction @ v.swapaxes(-1, -2)) * d[:, None]) @ v + correction * (s == 0)


def regularise(delta, lam=4):
    # Squared distance to the Eulerian correction with first-difference penalty.
    a, b, t = delta.shape
    M = np.empty((3, t))
    M[0, :] = M[-1, :] = -lam
    M[1, :] = 1 + 2 * lam
    M[1, [0, -1]] = 1 + lam
    return solve_banded((1, 1), M, delta.reshape(-1, t).T).T.reshape(a, b, t)


def generate(x, q, lv, rng, pit=None):
    n = x.shape[1]
    lo, hi = limits(q, lv, n)
    mid = quantiles(q, n, lv)
    rank = assign(x, mid)
    eps = rank - x
    pairs = pairwise(x, exact(x, mid), lam=4, sweeps=2)
    updated = relax(x, pairs, lo, hi)
    vals = {"native": x, "rank": rank, "pairs": pairs, "relax": updated}
    vals["project"] = project(x, lo, hi)
    # Intervals vs exact midpoints. ECC-Q at probability k/(m+1) is feasible.
    u = (np.arange(n) + 1.0)[None, :, None] / (n + 1)
    vals["ecc_q"] = assign(x, at(q, lv, u))
    vals["ecc_r"] = assign(x, at(q, lv, np.sort(rng.random(x.shape), axis=1)))
    # Draw once without the time dimension as a sensitivity to artificial jitter.
    vals["ecc_r_common"] = assign(x, at(q, lv, np.sort(rng.random(x.shape[:2] + (1,)), axis=1)))
    vals["stratified"] = assign(
        x, at(q, lv, (np.arange(n)[None, :, None] + rng.random(x.shape)) / n)
    )
    spread = x.std(axis=1, keepdims=True)
    a = (x - x.mean(axis=1, keepdims=True)) / np.where(spread > 0, spread, 1.0)
    vals["ecc_t"] = at(q, lv, ndtr(a))
    vals["shift"] = x + eps.mean(axis=1, keepdims=True)
    vals["affine"] = mid.mean(axis=1, keepdims=True) + a * mid.std(axis=1, keepdims=True)
    vals["half"] = (x + rank) * 0.5
    vals["filter"] = x + gaussian_filter1d(eps, 1.5, axis=-1)
    vals["filter_q"] = x + gaussian_filter1d(vals["ecc_q"] - x, 1.5, axis=-1)
    vals["ridge"] = x + regularise(eps)
    vals["dual"] = assign(x + dual(eps, x), mid)
    # Historical probability-scale ranks are available only in the hospital subset.
    if pit is not None:
        vals["dual_pit"] = assign(x + dual(eps, pit), mid)
        vals["history"] = assign(pit + rng.uniform(-1e-8, 1e-8, size=pit.shape), mid)
    for k in ["shift", "affine", "half", "filter", "filter_q", "ridge", "ecc_t"]:
        vals[k + "_project"] = project(vals[k], lo, hi)
    for k in ["relax", "pairs", "rank", "project", "ecc_q", "stratified"] + [
        k for k in vals if k.endswith("_project")
    ]:
        v = np.sort(vals[k], axis=1)
        assert np.all(v >= lo - 1e-10) and np.all(v <= hi + 1e-10)
    return vals, lo, hi


def offdiag(x, y):
    # Fair for IID draws only, here a sensitivity to the diagonal pair terms.
    n = x.shape[1]
    a = crps(x, y)
    return (a * n - np.abs(x - y[:, None]).mean(axis=1)) / (n - 1)


def scores(p, y):
    output = ev.summary(p, y)
    y1 = np.abs(y[:, -1:] - y[:, :1])
    y2 = np.abs(y[:, 2:] - y[:, :-2]).max(axis=-1, keepdims=True)
    z1 = np.abs(p[:, :, -1:] - p[:, :, :1])
    z2 = np.abs(p[:, :, 2:] - p[:, :, :-2]).max(axis=-1, keepdims=True)
    output["displacement"] = crps(z1, y1)[:, 0]
    output["two_step"] = crps(z2, y2)[:, 0]
    output["offdiag_step"] = offdiag(p, y).mean(1)
    output["offdiag_ramp"] = offdiag(
        np.abs(np.diff(p, axis=-1)).max(-1, keepdims=True),
        np.abs(np.diff(y, axis=-1)).max(-1, keepdims=True),
    )[:, 0]
    return output


def unit(x, raw, lv, y, fam, name="", dates=None, pit=None, seed=29174):
    rng = np.random.default_rng(crc32(str(name).encode()) + seed)
    paths, lo, hi = generate(x, raw, lv, rng, pit)
    if dates is not None:
        lo, hi = lo.clip(min=0), hi.clip(min=0)
        paths = {k: p.clip(min=0) for k, p in paths.items()}
    row = dict(n=len(y), name=name, family=fam, metrics={k: scores(v, y) for k, v in paths.items()})
    violations = []
    for k, v in paths.items():
        z = np.sort(v, axis=1)
        miss = (z < lo - 1e-10) | (z > hi + 1e-10)
        violations.append(
            dict(
                method=k, cell=miss.mean(), column=miss.any(1).mean(), case=miss.any((1, 2)).mean()
            )
        )
    row["violations"] = pd.DataFrame(violations).set_index("method")
    if dates is not None:
        row["dates"] = dates
    return row


def public(task, n=32):
    name, fam, x, q, _, y = inputs(task)
    v = x[:, np.random.default_rng(crc32(name.encode()) + 741).permutation(64)[:n]]
    return (
        unit(v, q[:, 0], LEVELS, y, fam, name),
        unit(v, q[:, 0, :, 3:-3], LEVELS[3:-3], y, fam, name),
    )


def sense(g):
    i = g["subset"]
    kwargs = dict(x=g["path"], y=g["y"][i], fam=g["group"], name=g["name"], dates=g["dates"][i])
    p = g["pit"][i, :, :48]
    return (
        unit(raw=g["q"][i, :48], lv=LEVELS, pit=p, **kwargs),
        unit(raw=g["q"][i, :48, 3:-3], lv=LEVELS[3:-3], pit=p, **kwargs),
        unit(raw=g["mixed"][i], lv=Q13, pit=g["w_pit"][i], **kwargs),
    )


def report(rows, label):
    with tempfile.TemporaryDirectory() as work:
        ev.OUT = Path(work)
        df = ev.report(rows, list(rows[0]["metrics"]), label, details=False)
        df = df[df.ref.isin(["native", "relax", "rank", "pairs", "filter"]) | df.method.eq("relax")]
        df.to_csv(HERE / (label + "_scores.csv"), index=False, float_format="%.7f")
        if not "dates" in rows[0]:
            src = ev.OUT / (label + "_raw.csv")
            (HERE / src.name).write_bytes(src.read_bytes())
        violation = pd.concat([g["violations"] for g in rows]).groupby(level=0).mean()
        violation.to_csv(HERE / (label + "_violations.csv"), float_format="%.7f")
    # Reproduce original intervals.py and interval_checks.py results.
    ref = pd.read_csv(HERE.parent / (label.replace("ctrl", "intervals") + "_scores.csv"))
    data = df.merge(ref, on=["method", "ref", "metric"], suffixes=("_new", "_old"))
    assert len(data) > 30
    for key in ["low", "high", "gain"]:
        np.testing.assert_allclose(data[key + "_new"], data[key + "_old"], atol=2e-6)


def run():
    with ThreadPoolExecutor(max_workers=3) as pool:
        from functools import partial

        for n in (32, 16, 64):
            a, b = zip(*pool.map(partial(public, n=n), tasks()))
            report(a, "public_ctrl" if n == 32 else "public_ctrl_" + str(n))
            report(b, "public_ctrl_cap_" + str(n))
        a, b, c = zip(*pool.map(sense, hospital()))
        report(a, "nhs_ctrl")
        report(b, "nhs_ctrl_cap")
        report(c, "nhs_weather_ctrl")


if __name__ == "__main__":
    run()
