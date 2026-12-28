"""Two checks on the saved 17-origin losses of the paper's models. No new fits.

1. Kink: K(t) = [L(t-1) + L(t+1)] / 2 - L(t) on the training dates, at the training origin and elsewhere.
2. Whole-patch shift: optimism of models trained at midnight, scored 14, 15 and 16 readings earlier.
Writes aggregates only.
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[4]
sys.path[:0] = [str(ROOT / "code/scripts/icml_comparison" / d) for d in ("recall", "overlap")]
import issue_summary as s  # noqa: E402

OUT = ROOT / "results/experiments/icml_comparison/practice/tables"


def band(z):
    r = s.statistic(z)
    return [r["mean"], r["lo"], r["hi"], r["minimum"], r["maximum"]]


def kink(z):
    """Second difference at the 15 inner origins, 16:30 to 23:30. Positive: a local dip of the loss."""
    return (z[:, :-2] + z[:, 2:]) / 2 - z[:, 1:-1]


def main(sources, models):
    rows = []
    for src in sources:
        _, _, _, g, day = s.ft.ordered(src)
        meta = g.repeat(2), day.ravel()
        gf, df = s.ft.later(src)[-2:]
        for model in models:
            orders = {}
            for arm in ("incumbent", "midnight", "uniform"):
                (a, b, c), _ = s.collect(s.ft.OUT.parent, src, model, arm, len(meta[0]), len(gf), orders)
                a, b = np.split(s.estimators(np.concatenate([a, b], 2), *meta), 2, axis=1)
                for name, z, level in (("in", a, a), ("out", b, b), ("optimism", b - a, b)):
                    k = 100 * kink(z) / level[:, [1]]  # % of the loss at 16:30 on the same dates
                    for j in range(15):
                        rows.append([src, model, arm, "kink_" + name, j, *band(k[:, j])])
                    other = np.abs(k[:, 1:])
                    rows.append([src, model, arm, "placebo_max_" + name, -1, *band(other.max(1))])
                    if name == "in":
                        rows.append([src, model, arm, "kink_excess_in", 0, *band(k[:, 0] - other.max(1))])
                r = b - a
                for j in range(17):
                    rows.append([src, model, arm, "optimism", j - 1, *band(r[:, j])])
                own = {"incumbent": 1, "midnight": 16}.get(arm)
                if own:  # share of the optimism at the training origin that is left elsewhere
                    for j in range(17):
                        rows.append([src, model, arm, "share", j - 1, *band(100 * r[:, j] / r[:, own])])
                if arm == "midnight":  # shift = 15 - j, column 0 is 16:00
                    rows.append([src, model, arm, "whole_patch_minus_15", 16, *band(r[:, 0] - r[:, 1])])
                    rows.append([src, model, arm, "whole_patch_minus_8", 16, *band(r[:, 0] - r[:, 8])])
                    rows.append([src, model, arm, "share_at_16", 16, *band(100 * r[:, 0] / r[:, 16])])
                    rows.append([src, model, arm, "share_at_15", 15, *band(100 * r[:, 1] / r[:, 16])])
                    rows.append([src, model, arm, "share_at_8", 8, *band(100 * r[:, 8] / r[:, 16])])
                    low = r[:, 1:16].min(1)
                    rows.append([src, model, arm, "lowest_share", -1, *band(100 * low / r[:, 16])])
                if arm == "incumbent":
                    for d in (1, 8, 15):
                        rows.append([src, model, arm, f"share_at_{d}", d, *band(100 * r[:, 1 + d] / r[:, 1])])
                    rows.append([src, model, arm, "rebound_15_minus_8", 15, *band(r[:, 16] - r[:, 9])])
    OUT.mkdir(parents=True, exist_ok=True)
    d = pd.DataFrame(rows, columns=["src", "model", "arm", "metric", "at", "value", "lo", "hi", "min_run", "max_run"])
    d.to_csv(OUT / f"saved_curves_{'_'.join(sources + models)}.csv", index=False, float_format="%.6g")


if __name__ == "__main__":
    main(sys.argv[1:2], sys.argv[2:3])  # one panel and one model per process
