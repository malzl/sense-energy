"""Matched controls at development origins, including spline adaptations and an increment forecast."""

import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(os.environ["C"]) / "competitors"))
from concurrent.futures import ThreadPoolExecutor
from zlib import crc32

import numpy as np
from ask import forecasts as twice
from bands import forecasts, minimax
from benchmark import inputs
from controls import generate
from intervals import limits, relax
from operations import LEVELS, assign, evaluate, quantiles, results
from public_inputs import tasks
from splines import modify, ts
from streams import hospital


def compare(x, q, y, family, name="", dates=None, alt=None, pit=None):
    n = x.shape[1]
    sel = forecasts(x, q, LEVELS)
    rank = sel["rank"]
    lo, hi = limits(q, LEVELS, n)
    mid = quantiles(q, n, LEVELS)
    z = sel["interval_envelope"]
    out = {k: sel[k] for k in ["native", "ecc", "rank", "interval", "smooth", "band"]}
    out["proposed"] = z
    out["restore"] = assign(z, mid)
    out["direct"] = minimax(x, x, lo, hi)[0]
    c, _, _ = generate(x, q, LEVELS, np.random.default_rng(crc32(name.encode()) + 9), pit=pit)
    for k in [
        "affine",
        "half",
        "dual",
        "filter_project",
        "ecc_t",
        "stratified",
        "ridge",
        "relax",
        "dual_pit",
        "project",
    ]:
        if k in c:
            out[k] = c[k]
    if alt is not None:
        out.update(alt)
    qold = np.sort(sel["ecc"], axis=1)
    out["spline"] = modify(x, qold)
    out["cubic"] = ts(x, sel["ecc"])
    for lam, sw in ((1, 6), (16, 6), (4, 1), (4, 12)):
        v = relax(x, rank, lo, hi, lam=lam, sweeps=sw)
        out[f"lambda{lam}_sweeps{sw}"] = minimax(x, v, lo, hi)[0]
    return results(name, family, out, y, dates)


def public(task):
    name, fam, x, q, ctx, y = inputs(task)
    rng = np.random.default_rng(crc32(name.encode()) + 741)
    v = x[:, rng.permutation(64)[:32]]
    a, r = twice(ctx, q, LEVELS, 64, rng)
    alt = dict(ask=a[:, :32], ask_ranks=assign(r[:, :32], quantiles(q[:, 0], 32, LEVELS)))
    return compare(v, q[:, 0], y, fam, name, alt=alt)


def sense(g):
    i = g["subset"]
    return compare(
        g["path"].clip(min=0),
        g["q"][i, :48].clip(min=0),
        g["y"][i],
        g["group"],
        dates=g["dates"][i],
        pit=g["pit"][i, :, :48],
    )


if __name__ == "__main__":
    with ThreadPoolExecutor(max_workers=5) as pool:
        for label, units in [
            ("sensitivity_public", list(pool.map(public, tasks()))),
            ("sensitivity_sites", list(pool.map(sense, hospital()))),
        ]:
            evaluate.report(units, ["native", "proposed", "ecc", "rank"], label)
