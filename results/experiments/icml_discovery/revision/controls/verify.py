"""Small independent checks on the outcomes and aggregate score tables."""

import argparse
from pathlib import Path
from controls import PUBLIC, minimum, summarize
from kernels import allowance, block_reductions, laws
import pandas as pd
import numpy as np


def close(x, y):
    np.testing.assert_allclose(x, y, atol=1.0e-9, rtol=0.0)


def mathematical_checks():
    rng = np.random.default_rng(413)
    for t, rate in ((168, 1), (48, 2)):
        z = rng.uniform(0.0, 2.0, (20, t)).round(2)
        z[0] = 0
        z[1] = 0.1
        z[2] = 1.0
        # Independent check of the lowest feasible cap by bisection.
        low = np.zeros(len(z))
        high = z.max(1)
        for _ in range(60):
            mid = (low + high) * 0.5
            draw = np.maximum(z - mid[:, None], 0)
            feasible = (draw.max(1) <= 0.2) & (draw.sum(1) <= rate * 0.4)
            low = np.where(feasible, low, mid)
            high = np.where(feasible, mid, high)
        close(minimum(z), high)
        # Recalculate every action by direct subtraction from observed demand.
        truth = []
        for duration in (2, 4):
            k = rate * duration
            for i in range(t - k + 1):
                a = z.copy()
                a[:, i : i + k] -= 0.4 / duration
                truth.append(z.max(1) - np.maximum(a.max(1), 0))
        close(block_reductions(z), np.array(truth).T)
        u = z[None]
        for x in laws(u, allowance(u, True), 413):
            close(np.sort(x, 1), np.sort(u, 1))
            close(minimum(x), minimum(u))
            close(block_reductions(x), block_reductions(u))
    # Verify the exact weighted score with a quadratic pairwise sum.
    p = np.array([[0.0, 2.0, 2.0, 1.0], [1.0, 2.0, 3.0, 4.0], [1.0, 1.0, 1.0, 1.0]])
    y = np.array([1.0, 4.0, 1.0])
    w = np.array([0.50, 0.25, 0.20, 0.05])
    result = summarize(p, y, w)
    close(
        result["crps"],
        100
        * (
            np.abs(p - y[:, None]) @ w
            - 0.5 * w @ np.abs(p[:, :, None] - p[:, None]) @ w
        ),
    )
    close(result["short50"], [100, 100, 0])
    close(result["short95"], [0, 100, 0])
    close([result[f"pit_{k}"][2] for k in range(1, 11)], np.full(10, 10.0))


def tables(folder, task, compare):
    def get(label):
        f = f"{task}_{label}.csv"
        data = pd.read_csv(folder / f)
        assert data.task.eq(task).all() and not data.isna().any().any()
        if compare is not None:
            pd.testing.assert_frame_equal(
                data, pd.read_csv(compare / f), atol=1.0e-8, rtol=0.0
            )
        return data

    c = get("coverage")
    p = get("paired")
    d = get("decisions")
    close(c.filter(regex="^pit_[0-9]+$").sum(axis=1), 100.0)
    assert (
        np.diff(c[["short50", "short80", "short90", "short95"]].values, axis=1) <= 1e-10
    ).all()
    assert c.crps.min() >= -1.0e-10
    ix = c.set_index(["method", "target"])
    for row in p.itertuples():
        close(row.mean, ix.loc[(row.method, row.target), row.metric])
        close(row.ref_mean, ix.loc[(row.ref, row.target), row.metric])
        close(row.diff, row.mean - row.ref_mean)
        close(row.skill, 100.0 * (1.0 - row.mean / row.ref_mean))
        assert row.wins <= row.series
    for target in ("minimum", "peak", "post_own", "post_common", "gain_common"):
        close(ix.loc[("budget", target), "crps"], ix.loc[("history", target), "crps"])
    r = d.iloc[0]
    assert r["sample"] == "all"
    for m in ["history", "free"]:
        assert (d[m] <= d.oracle + 1.0e-9).all()
        assert (d[f"regret_{m}_law"] >= -1.0e-9).all()
        close(d[f"regret_{m}_oracle"], d.oracle - d[m])
        close(r[m], ix.loc[(m, "peak"), "truth"] - ix.loc[(m, "post_own"), "truth"])
        close(r.history, ix.loc[(m, "gain_common"), "truth"])
    if len(d) > 1:
        changed = d.iloc[1]
        assert changed["sample"] == "changed"
        close(changed.changed, 100.0)
        for metric in ("free_minus_history", "regret_history_law", "regret_free_law"):
            close(r[metric], changed[metric] * r.changed / 100.0)
    print(task, "passed")


if __name__ == "__main__":
    q = argparse.ArgumentParser(description=__doc__)
    q.add_argument("folder", type=Path)
    q.add_argument("--compare", type=Path)
    q.add_argument("--tasks", nargs="+", default=list(PUBLIC))
    args = q.parse_args()
    mathematical_checks()
    for task in args.tasks:
        tables(args.folder, task, args.compare)
