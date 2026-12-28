"""Separate changes to the forecast within and below the actionable peak band."""

import argparse
import ctypes as ct
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd
from evaluate import BASE, COLS, FULL, LOCAL, NATIVE, OUT, calc, comparisons, group, load, vec
from extra import TASKS, panel

lib = ct.CDLL(str(BASE / "perturb.so"))
perm = lib.perturb
perm.argtypes = [ct.c_int] * 4 + [vec] * 3
perm.restype = ct.c_int


def run(name, jobs, matched):
    permute = lib.matched if matched else perm
    permute.argtypes = perm.argtypes
    permute.restype = ct.c_int
    if name in FULL + NATIVE:
        meta = pd.read_csv(LOCAL / name / "test/index.csv")
        y, x = [load(name, "test", k) for k in ("y", "daily")]
    else:
        meta, y, x = panel(name)
    x = np.ascontiguousarray(x, dtype=float)
    n, m, t = x.shape
    print(name, n, m, t, flush=True)
    truth = calc(x, y)
    original = (
        pd.read_csv(OUT / f"pairs_{name}.csv")
        .query("method=='history' and ref=='shuffled' and block_days==14")
        .set_index("metric")
    )
    for col, a in truth.items():
        np.testing.assert_allclose(
            group(a, meta.j.values), original.loc[col, "mean"], atol=1e-10, rtol=0
        )
    margin = np.sort(x, axis=1)

    def score(seed):
        low, high = np.empty_like(x), np.empty_like(x)
        assert permute(n, m, t, seed, x, low, high) == 0
        cutoff = x.max(axis=2, keepdims=True) - 0.2
        assert np.all(np.where(x <= cutoff, low <= cutoff, low == x))
        assert np.all(np.where(x <= cutoff, high == x, True))
        if matched:
            np.testing.assert_array_equal((low != x).sum(axis=1), (high != x).sum(axis=1))
        scores = {}
        for label, z in [("below", low), ("near", high)]:
            np.testing.assert_array_equal(np.sort(z, axis=1), margin)
            vals = calc(z, y)
            if label == "below":
                for col in set(COLS) - {"energy", "variogram"}:
                    np.testing.assert_allclose(
                        truth[col], vals[col], atol=1e-9, rtol=0, err_msg=col
                    )
            vals["changed"] = 100 * (x != z).mean((1, 2))
            if matched:
                vals["absolute_change"] = np.abs(x - z).mean((1, 2))
            scores[label] = vals
        print(name, seed, "verified", flush=True)
        return scores

    with ThreadPoolExecutor(max_workers=jobs) as pool:
        sims = list(pool.map(score, range(10)))
    truth["changed"] = np.zeros(n)
    if matched:
        truth["absolute_change"] = np.zeros(n)
    agg = {"history": truth}
    for key in ("below", "near"):
        agg[key] = {metric: np.mean([s[key][metric] for s in sims], axis=0) for metric in truth}
    tables = []
    for block in (14, 5):
        for ref in ("history", "below"):
            data = {
                "history": agg[ref],
                **{k: v for k, v in agg.items() if k not in ("history", ref)},
            }
            a = comparisons(name, meta, data, block).query("method!='history'").copy()
            a["ref"] = ref
            tables.append(a)
    out = pd.concat(tables)
    assert len(out) == 2 * 3 * len(truth)
    kind = "matched_swap" if matched else "perturb"
    out.to_csv(OUT / f"{kind}_{name}.csv", index=False)
    print(name, "complete", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--matched", action="store_true")
    ap.add_argument("--jobs", type=int, default=5)
    ap.add_argument("tasks", nargs="*")
    args = ap.parse_args()
    for task in args.tasks or NATIVE + FULL + ["fev_" + k for k in TASKS]:
        run(task, args.jobs, args.matched)
