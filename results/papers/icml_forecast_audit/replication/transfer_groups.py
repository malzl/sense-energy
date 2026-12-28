"""Independent check of both issue times and of sensitivity to any one organisation.

Recompute losses from the individual folds. Only aggregate counts and ranges
are written. An omission affects evaluation, never training.
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

import forecast_transfer as ft


def losses(src, name, reps):
    rows = {k: [] for k in ("train", "test", "future")}
    for r in range(reps):
        for i in range(5):
            with np.load(ft.files(src, r, i, name), allow_pickle=False) as a:
                cols = np.searchsorted(a["times"], (336, 351))
                assert np.array_equal(a["times"][cols], [336, 351])
                for key in ("train", "test"):
                    observed = a[key].repeat(2)
                    assert not (a["val"].repeat(2) & observed).any()
                    rows[key].append(
                        np.where(observed[:, None], a["cr"][:, cols], np.nan)
                    )
                rows["future"].append(a["future"][:, cols])
    for key, n in [("train", 3), ("test", 1), ("future", 5)]:
        assert (np.isfinite(rows[key]).sum(0) == n * reps).all()
        rows[key] = np.nanmean(rows[key], axis=0, dtype=np.float64)
    return rows


def benefit(x):
    return 100 * (1 - x[:, 1] / x[:, 0])


def grouped(index, x, omit=False):
    # All observations, followed by either each group excluded or each group alone.
    _, ids = np.unique(index, return_inverse=True)
    total = np.bincount(ids)
    sums = np.column_stack([np.bincount(ids, weights=col) for col in x.T])
    if omit:
        total = len(x) - total
        sums = x.sum(axis=0) - sums
    return np.vstack([x.mean(axis=0), sums / total[:, None]])


def comparison(src, reps, root):
    _, _, sites0, groups0, _ = ft.ordered(src)
    _, sites, _, groups, _ = ft.later(src)
    assert np.array_equal(np.unique(sites0), np.unique(sites))
    assert np.array_equal(np.unique(groups0), np.unique(groups))
    table = pd.read_csv(root / "transfer_metrics.csv")
    lookup = table[table.src == src].set_index(["arm", "metric"])["mean"]
    rows = []
    data = {a: losses(src, a, reps) for a in ft.ARMS}
    for omit in (True, False):
        ix = (groups0 if omit else sites0).repeat(2)
        ix2 = groups if omit else sites
        fixed = grouped(ix2, data["incumbent"]["future"], omit)
        for arm, a in data.items():
            tr = benefit(grouped(ix, a["train"], omit))
            te = benefit(grouped(ix, a["test"], omit))
            new = grouped(ix2, a["future"], omit)
            for metric, x in [
                ("train", tr),
                ("held", te),
                ("gap", te - tr),
                ("later", benefit(new)),
                ("new_policy", 100 * (1 - new[:, 1] / fixed[:, 0])),
                ("retraining_pp", 100 * (fixed[:, 1] - new[:, 1]) / fixed[:, 0]),
                ("early_cost", 100 * (new[:, 0] / fixed[:, 0] - 1)),
            ]:
                np.testing.assert_allclose(x[0], lookup[arm, metric], atol=2e-8)
                z = x[1:]
                rows.append(
                    {
                        "src": src,
                        "arm": arm,
                        "metric": metric,
                        "comparison": "omit_group" if omit else "individual_series",
                        "n": len(z),
                        "positive": (z > 0).sum(),
                        "negative": (z < 0).sum(),
                        "mean": z.mean(),
                        "median": np.median(z),
                        "minimum": z.min() if omit else np.nan,
                        "maximum": z.max() if omit else np.nan,
                    }
                )
    return rows


def run(reps=4, sources=ft.SOURCES, dest=None):
    if dest is None:
        dest = ft.OUT / ("tables" if reps == ft.REPEATS else f"interim{reps}")
    df = pd.DataFrame(row for src in sources for row in comparison(src, reps, dest))
    assert not df.duplicated(["src", "arm", "metric", "comparison"]).any()
    df.to_csv(dest / "transfer_groups.csv", index=False, float_format="%.11g")
    print("Group comparisons", len(df))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--repetitions", type=int, choices=range(1, ft.REPEATS + 1), default=ft.REPEATS
    )
    ap.add_argument(
        "--sources", nargs="+", choices=ft.SOURCES, default=list(ft.SOURCES)
    )
    ap.add_argument("--dest", type=Path)
    args = ap.parse_args()
    run(args.repetitions, args.sources, args.dest)
