"""Compare later forecasts with a fixed 16:30 reference on the same observations.

Each fit has already been selected on validation scores averaged over both
issue times. Later outcomes never enter model or checkpoint selection.
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

import update_grid as grid
from application import weights


def reductions(x):
    e, m, alt = x.T
    assert (x > 0).all()
    same = 100 * (1 - m / e)
    extra = 100 * (m - alt) / e
    combined = 100 * (1 - alt / e)
    np.testing.assert_allclose(same + extra, combined, atol=1e-10)
    return {
        "same": same,
        "extra": extra,
        "combined": combined,
        "at_midnight": 100 * (1 - alt / m),
    }


def summarise(src, models, tables, allow_partial):
    _, j, _, g, day = grid.later(src)
    if len(set(zip(j, day, strict=True))) != len(day):
        raise ValueError("Duplicate later target")
    selected = pd.read_csv(tables / "grid_selected.csv")
    selected = selected[selected.src == src].set_index(
        ["model", "decay", "schedule"], verify_integrity=True
    )
    records = []
    for model in models:
        for decay in grid.DECAYS:
            if allow_partial and any(
                (model, decay, s) not in selected.index for s in ("early", "late")
            ):
                continue
            scores = []
            for fold in range(5):
                with (
                    np.load(
                        grid.pathof(model, src, fold, "early", decay),
                        allow_pickle=False,
                    ) as a,
                    np.load(
                        grid.pathof(model, src, fold, "late", decay), allow_pickle=False
                    ) as b,
                ):
                    for mask in ("train", "test", "val"):
                        np.testing.assert_array_equal(a[mask], b[mask])
                    for r, origin in ((a, "early"), (b, "late")):
                        assert (
                            r["model"],
                            r["src"],
                            r["fold"],
                            r["schedule"],
                            r["decay"],
                        ) == (model, src, fold, origin, decay)
                        assert r["future"].shape == (len(j), 2)
                    scores.append(np.column_stack([a["future"], b["future"][:, 1]]))
            x = np.mean(scores, axis=0, dtype=np.float64)
            e = selected.loc[model, decay, "early"]
            m = selected.loc[model, decay, "late"]
            np.testing.assert_allclose(
                x.mean(0),
                [e.later_early, e.later_midnight, m.later_midnight],
                rtol=1e-8,
            )
            # Scores and replicates have a common reference. Ratios cancel total weight.
            stats = reductions(np.vstack([x.mean(0), weights(g, day, x)]))
            row = {"src": src, "model": model, "decay": decay}
            for k, values in stats.items():
                lo, hi = np.percentile(values[1:], [2.5, 97.5])
                row.update({k: values[0], k + "_lo": lo, k + "_hi": hi})
            np.testing.assert_allclose(
                [row["same"], row["same_lo"], row["same_hi"]],
                [e.later, e.later_lo, e.later_hi],
                atol=2e-7,
            )
            records.append(row)
    return records


def run(sources=grid.SOURCES, tables=None, allow_partial=False):
    if tables is None:
        tables = grid.OUT / ("interim" if allow_partial else "tables")
    data = pd.DataFrame(
        row for s in sources for row in summarise(s, grid.MODELS, tables, allow_partial)
    )
    if not allow_partial:
        assert len(data) == len(sources) * len(grid.MODELS) * len(grid.DECAYS)
    assert np.isfinite(data.iloc[:, 3:]).all().all()
    file = tables / "grid_policy.csv"
    data.to_csv(file, index=False, float_format="%.11g")
    print("Paired comparisons on later dates", len(data))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--sources", nargs="+", choices=grid.SOURCES, default=list(grid.SOURCES)
    )
    ap.add_argument("--tables", type=Path)
    ap.add_argument("--partial", action="store_true")
    args = ap.parse_args()
    run(args.sources, args.tables, args.partial)
