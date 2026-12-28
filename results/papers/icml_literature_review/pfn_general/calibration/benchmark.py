"""Matched 31 public tasks. Every model sees the same historical window."""

from concurrent.futures import ThreadPoolExecutor
from zlib import crc32

import numpy as np
from ask import forecasts
from combine_paths import assign
from evaluate import algorithms, diagnostic, report, summary
from optimality.certificate import objective, pairwise
from public_inputs import LEVELS, TEMP, tasks
from streams import quantiles


def inputs(task):
    name, fam, ids, ctx, y, _ = task
    scale = np.nanmean(np.abs(ctx.astype(float)), axis=1)
    results = []
    for kind in ["paths", "margins"]:
        with np.load(TEMP / f"{kind}_{name}.npz") as f:
            np.testing.assert_array_equal(f["sel"], ids)
            results.append(f["forecast"].astype(float))
    x = results[0] / scale[:, None, None]
    q = results[1] / scale[:, None, None, None]
    assert x.shape == (len(y), 64, y.shape[1]) and q.shape == (len(y), 2, y.shape[1], len(LEVELS))
    return name, fam, x, q, ctx / scale[:, None], y / scale[:, None]


def assess(task):
    name, fam, x, raw, ctx, y = inputs(task)
    rng = np.random.default_rng(crc32(name.encode()) + 741)
    source = x[:, rng.permutation(64)]
    ask, ranks = forecasts(ctx, raw, LEVELS, 64, rng)
    ans = {}
    for n in (16, 32, 64):
        v = source[:, :n]
        paths = {"native": v}
        q = raw[:, 0]
        full = quantiles(q, n, LEVELS)
        cap = full.clip(q[:, None, :, 3], q[:, None, :, -4])
        for grid, z in [("full", full), ("cap", cap)]:
            a = algorithms(v, z, extended=n == 32)
            a["pairs"] = pairwise(v, a["penalty"], lam=4.0, sweeps=2)
            assert np.all(
                objective(v, a["pairs"]) <= objective(v, a["penalty"]) * (1 + 1.0e-9) + 1.0e-9
            )
            paths.update({grid + "_" + k: m for k, m in a.items()})
            paths[grid + "_second"] = assign(ranks[:, :n], z)
        paths["second"] = ask[:, :n]
        out = {k: summary(p, y, more=n == 32) for k, p in paths.items()}
        diag = {k: diagnostic(p, y) for k, p in paths.items()}
        ans[n] = dict(n=len(y), name=name, family=fam, metrics=out, diag=diag)
    return ans


if __name__ == "__main__":
    with ThreadPoolExecutor(max_workers=4) as pool:
        out = list(pool.map(assess, tasks()))
    for n in (16, 32, 64):
        report(
            [d[n] for d in out],
            [
                "native",
                "full_rank",
                "cap_rank",
                "full_second",
                "cap_second",
                "second",
                "full_penalty",
                "cap_penalty",
            ],
            f"public_{n}",
        )
