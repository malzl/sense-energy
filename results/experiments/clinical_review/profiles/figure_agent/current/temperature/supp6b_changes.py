"""Supplementary Fig. 6b: paired differences in CRPS for trusts, without the seasonal comparison.

Brief: ``../temperature_brief.md`` (22 December 2026). Layout, scales, row wording and numbers are
those of ``focused/figure_code/changes.py`` (kept unchanged, read only) minus the row whose second
forecast is ``chronos_climatology_empirical``. Four rows in each facet: temperature forecast against
the calendar; ranks of past errors against one common rank and against shuffled sites; site against
direct ridge regression. 1,924 trust-days, 12 trusts; intervals from 3,999 paired resamples of 14-day
blocks (``hierarchy/changes_data.csv``, not recomputed).
"""

import sys
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
sys.dont_write_bytecode = True
ROOT = HERE.parents[6]
sys.path.insert(0, str(ROOT / "results/papers/clinical_forecasting/focused/figure_code"))

import changes as old  # noqa: E402

F, N = old.F, old.N
N.OUT = HERE / "out"
NAME = "changes_four"
ROWS = {k: v for k, v in old.ROWS.items() if k[1] != "chronos_climatology_empirical"}


def main():
    assert len(ROWS) == 4 and len(old.ROWS) == 5
    df = pd.read_csv(N.DRAFT / "hierarchy/changes_data.csv")
    assert (df.metric.eq("crps") & df.block_days.eq(14) & df.draws.eq(3999)).all()
    df = df.set_index(["a", "b", "target"])
    fig, axes = F.axes_row("half", F.FIG6_ROW2, 2, left=F.FACET_LEFT + 4.0, top=F.FACET_TOP)
    out = []
    for ax, (target, header) in zip(axes, F.TARGET_FACETS.items(), strict=True):
        x = df.loc[[(a, b, target) for a, b in ROWS]]
        (left, right), ticks = old.XAXIS[target]  # the earlier scales
        assert x.lo.min() > left and x.hi.max() < right
        N.style_axis(ax, grid="x")
        N.reference(ax, x=0.0)
        F.estimate_rows(ax, x.estimate, x.lo, x.hi)
        F.row_axis(ax, list(ROWS.values()))
        ax.set_xlim(left, right)
        ax.set_xticks(ticks, [f"{t:g}".replace("-", "\u2212") for t in ticks])
        F.facet_header(ax, header)
        rows = [v.replace("\n", " ") for v in ROWS.values()]
        out.append(x.reset_index().assign(row=rows, facet=header))
        for name, r in zip(rows, x.itertuples(), strict=True):
            print(f"{header:18s} {name:32s} {r.estimate:+.3f} [{r.lo:+.3f}, {r.hi:+.3f}]")
    axes[1].tick_params(axis="y", labelleft=False)
    F.span_xlabel(axes, N.LABELS["crps_change"])
    N.save(fig, NAME, data=pd.concat(out, ignore_index=True).drop(columns="group"))


if __name__ == "__main__":
    main()
