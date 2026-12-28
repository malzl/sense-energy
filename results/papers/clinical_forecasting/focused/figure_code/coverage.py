"""Fig. 6c (float fig_trusts): coverage of central 80% prediction intervals, one facet per target
(half-hourly total, coincident peak).

Data (frozen, not recomputed): ``hierarchy/coverage_data.csv`` of the draft (written by
``hierarchy/coverage.py`` from ``hierarchy/scores.csv``): share of outcomes inside the central
80% interval (%) on the same 1,924 trust-days, with 95% intervals from 3,999 resamples of 14-day
blocks. Rows top to bottom: Chronos-3 Large with the calendar or daily temperature forecasts and
the ranks of past errors, or daily temperature forecasts and a common rank; ridge regression,
summed site forecasts or direct forecasts of the aggregate (daily temperature forecasts).

Encoding as panel b (``_fig45``): one estimate per row and facet, ``N.MEAN_MARKER`` on
``N.INTERVAL``; same rows, margins and facets. Each facet has its own x range of 22 points
(equal scale, different offset), so narrow half-hourly intervals stay visible. Dashed line:
nominal coverage, 80%.
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import _fig45 as F  # noqa: E402
import _nature as N  # noqa: E402

# (model, arm, method) -> row label, top to bottom (wording as in panel b).
ROWS = {
    ("chronos", "flag", "empirical"): "calendar,\npast ranks",
    ("chronos", "temperature", "empirical"): "temperature forecast,\npast ranks",
    ("chronos", "temperature", "shared_exact"): "temperature forecast,\ncommon rank",
    ("ridge", "temperature", "sites"): "site ridge",
    ("ridge", "temperature", "direct"): "direct ridge",
}
NOMINAL = 80.0
XAXIS = {"half_hour": (72.5, 94.5), "daily_peak": (67.5, 89.5)}  # 22 points each
TICKS = {"half_hour": [75, 80, 85, 90], "daily_peak": [70, 75, 80, 85]}


def main():
    df = pd.read_csv(N.DRAFT / "hierarchy/coverage_data.csv").set_index(
        ["model", "arm", "method", "target"]
    )
    # Cited in the results: 79.6% of half-hourly totals and 73.3% of coincident peaks.
    main_row = ("chronos", "temperature", "empirical")
    assert np.round(df.loc[(*main_row, "half_hour"), "estimate"], 1) == 79.6
    assert np.round(df.loc[(*main_row, "daily_peak"), "estimate"], 1) == 73.3

    fig, axes = F.axes_row("half", F.FIG6_ROW2, 2, left=F.FACET_LEFT + 4.0, top=F.FACET_TOP)
    out = []
    for ax, (target, header) in zip(axes, F.TARGET_FACETS.items(), strict=True):
        x = df.loc[[(*k, target) for k in ROWS]]
        assert x.lo.min() > XAXIS[target][0] and x.hi.max() < XAXIS[target][1]
        N.style_axis(ax, grid="x")
        N.reference(ax, x=NOMINAL)
        F.estimate_rows(ax, x.estimate, x.lo, x.hi)
        F.row_axis(ax, list(ROWS.values()))
        ax.set_xlim(*XAXIS[target])
        ax.set_xticks(TICKS[target])
        F.facet_header(ax, header)
        out.append(
            x.reset_index().assign(
                row=[v.replace("\n", " ") for v in ROWS.values()], facet=header, nominal=NOMINAL
            )
        )
    axes[1].tick_params(axis="y", labelleft=False)
    F.span_xlabel(axes, N.LABELS["coverage80"])
    N.save(fig, "coverage", data=pd.concat(out, ignore_index=True).drop(columns="group"))


if __name__ == "__main__":
    main()
