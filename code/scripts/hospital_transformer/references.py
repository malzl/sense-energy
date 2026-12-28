"""Validation scores of the benchmark's own methods, for context while tuning.

Same sites, issues and scorer as the test, moved to February and March 2025.
LightGBM and the simple methods take their quantiles from errors in this period,
so their CRPS here is in-sample. Their MAE is not.
"""

import sys

import numpy as np
from data import PRIVATE, daily_issues

from cadence_scores import score_fresh  # isort: skip
from models import Fit, dataset  # isort: skip

if __name__ == "__main__":
    a = dataset()
    va, ve = a["split"][2:4]
    moved = dict(a, split=np.r_[a["split"][:4], va, ve])
    for arm in sys.argv[1:]:
        fit = Fit(a, arm, deadline=None)
        total = np.zeros((77, 3))
        for b in daily_issues(a, va, ve):
            s = score_fresh(moved, int(b), fit.forecast(int(b), [0])[0])
            total[:, 0] += np.isfinite(s["crps"]).sum(1)
            total[:, 1] += np.nansum(s["crps"], 1, dtype=float)
            total[:, 2] += np.nansum(abs(s["residual"]), 1, dtype=float)
        crps, mae = 100 * (total[:, 1:] / total[:, :1]).mean(0)
        line = f"{arm} CRPS {crps:.3f} MAE {mae:.3f} n {int(total[:, 0].sum())}"
        print(line, flush=True)
        with (PRIVATE / "validation_references.txt").open("a") as f:
            f.write(line + "\n")
