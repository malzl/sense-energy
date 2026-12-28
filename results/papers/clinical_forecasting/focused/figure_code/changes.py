"""Fig. 6b (float fig_trusts): paired differences in CRPS on the same trust-days, one facet per
target (half-hourly total, coincident peak).

Data (frozen, not recomputed): ``hierarchy/changes_data.csv`` of the draft (written by
``hierarchy/changes.py`` from ``hierarchy/pairs.csv``, metric crps, 14-day blocks): CRPS of the
first forecast minus CRPS of the second (percentage points of the trust's summed estimation-period
mean import) on the same 1,924 trust-days; 95% intervals from 3,999 paired resamples of 14-day
blocks. Rows top to bottom (first vs second): Chronos-3 Large with the ranks of past errors, daily
temperature forecasts vs the calendar alone and vs typical temperatures; Chronos-3 Large with daily
temperature forecasts, ranks of past errors vs a common rank and vs shuffled sites; ridge
regression, summed site forecasts vs direct forecasts of the aggregate.

Encoding: one estimate per row and facet, ``N.MEAN_MARKER`` on ``N.INTERVAL`` (no open/filled
pair: the target is the facet). Each facet has its own x range (half-hourly differences are
about a quarter of the peak differences; on a shared axis their intervals hide under the markers).
Rows, margins and facets as in panel c (``_fig45``). Dashed line: no difference.
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import _fig45 as F  # noqa: E402
import _nature as N  # noqa: E402

# (first forecast, second forecast) -> row label, top to bottom. Line 1: what is tested;
# line 2: against what.
ROWS = {
    (
        "chronos_temperature_empirical",
        "chronos_flag_empirical",
    ): "temperature forecast\nvs calendar",
    (
        "chronos_temperature_empirical",
        "chronos_climatology_empirical",
    ): "temperature forecast\nvs typical",
    (
        "chronos_temperature_empirical",
        "chronos_temperature_shared_exact",
    ): "past ranks\nvs common rank",
    (
        "chronos_temperature_empirical",
        "chronos_temperature_shuffled_sites",
    ): "past ranks\nvs shuffled sites",
    ("ridge_temperature_sites", "ridge_temperature_direct"): "site ridge\nvs direct ridge",
}
# Facet x range and ticks (percentage points).
XAXIS = {
    "half_hour": ((-0.8, 0.45), [-0.6, -0.3, 0.0, 0.3]),
    "daily_peak": ((-3.0, 2.5), [-2, -1, 0, 1, 2]),
}


def main():
    df = pd.read_csv(N.DRAFT / "hierarchy/changes_data.csv")
    assert (df.metric.eq("crps") & df.block_days.eq(14) & df.draws.eq(3999)).all()
    df = df.set_index(["a", "b", "target"])
    # Numbers cited in the results: reductions of 0.53 [0.40, 0.67] (half-hourly total) and
    # 0.47 [0.21, 0.75] (coincident peak), daily vs typical temperatures.
    cited = {"half_hour": (-0.53, -0.67, -0.40), "daily_peak": (-0.47, -0.75, -0.21)}
    for target, numbers in cited.items():
        r = df.loc[("chronos_temperature_empirical", "chronos_climatology_empirical", target)]
        assert tuple(np.round([r.estimate, r.lo, r.hi], 2)) == numbers

    fig, axes = F.axes_row("half", F.FIG6_ROW2, 2, left=F.FACET_LEFT, top=F.FACET_TOP)
    out = []
    for ax, (target, header) in zip(axes, F.TARGET_FACETS.items(), strict=True):
        x = df.loc[[(a, b, target) for a, b in ROWS]]
        (left, right), ticks = XAXIS[target]
        assert x.lo.min() > left and x.hi.max() < right
        N.style_axis(ax, grid="x")
        N.reference(ax, x=0.0)
        F.estimate_rows(ax, x.estimate, x.lo, x.hi)
        F.row_axis(ax, list(ROWS.values()))
        ax.set_xlim(left, right)
        ax.set_xticks(ticks, [f"{t:g}".replace("-", "\u2212") for t in ticks])
        F.facet_header(ax, header)
        out.append(
            x.reset_index().assign(row=[v.replace("\n", " ") for v in ROWS.values()], facet=header)
        )
    axes[1].tick_params(axis="y", labelleft=False)
    F.span_xlabel(axes, N.LABELS["crps_change"])
    N.save(fig, "changes", data=pd.concat(out, ignore_index=True).drop(columns="group"))


if __name__ == "__main__":
    main()
