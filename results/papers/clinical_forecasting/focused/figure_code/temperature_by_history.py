"""Supplementary figure (temperature.tex, fig:weatherhistory): value of daily temperature forecasts
by the earlier difference in imports on cold (a) and hot (b) days.

Data (frozen, not recomputed): ``audit_dec/by_group.csv`` of the draft (written by
``audit_dec/weather_checks.py``; the old ``robustness/temperature_figure.py`` reads the same file).
Sites are ranked by the percentage difference in daily imports on cold (hot) days relative to
nearby days of the same weekday with moderate temperatures, June 2024 to May 2025 (at least five
matched dates), and split into five groups (``group`` 1 = lowest ... 5 = highest; 14 to 16 sites;
``mean_prior`` = group mean of that difference, %). Per group: mean reduction in CRPS relative to
the calendar one day ahead, June 2025 to 8 May 2026, sites weighted equally, for Chronos-3 Large
(``gain``, 95% range ``lower``-``upper``) and LightGBM fitted once (``trees``,
``tree_lo``-``tree_hi``); ranges = central 95% of 3,999 estimates with independent exponential
weights on 14-day blocks, groups fixed across draws. Positive values favour daily temperature
forecasts. The ``all`` rows of the file are not drawn.

Layout: ONE graphic of 164.6 mm (= .98 \\linewidth of the draft), because temperature.tex includes
it whole at that width, so it prints 1:1. Deviation from the specification, recorded here: as
LaTeX cannot letter the two panels of a single graphic, the letters a and b are drawn in the
artwork with the panel-letter style of panels.tex (``N.LETTER``). Both panels share the y scale
(tick labels on a only). Models by role colour (Chronos-3 Large blue, LightGBM bluish green),
filled circles, dodged within a group, 95% ranges as bars without caps; dashed line: no change.
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from matplotlib.lines import Line2D

sys.path.insert(0, str(Path(__file__).resolve().parent))
import _fig45 as F  # noqa: E402
import _nature as N  # noqa: E402

WIDTH = 164.6  # mm, .98 x 168 mm
HEIGHT = 64.0
LEFT, RIGHT, TOP, INNER = 13.0, 2.5, 5.0, 7.0  # mm; INNER = gap between the two axes
CONDITIONS = ["cold", "hot"]
# model -> (legend entry, colour, estimate, lower, upper); legend order.
MODELS = {
    "chronos": ("Chronos-3 Large", N.ROLE["foundation"], "gain", "lower", "upper"),
    "lightgbm": ("LightGBM", N.ROLE["trained"], "trees", "tree_lo", "tree_hi"),
}
OFFSET = 0.13  # horizontal dodge (group units)
GROUP_TICKS = ["lowest", "2", "3", "4", "highest"]


def main():
    tab = pd.read_csv(N.DRAFT / "audit_dec/by_group.csv")
    tab = tab[tab.condition.isin(CONDITIONS)].reset_index(drop=True)
    assert tab.groupby("condition").group.apply(list).map(lambda g: g == [1, 2, 3, 4, 5]).all()
    assert tab.n.between(14, 16).all()

    fig, ax_a = N.panel(WIDTH, HEIGHT, left=LEFT, right=RIGHT, top=TOP, legend_rows=1)
    pos = ax_a.get_position()
    inner = INNER / WIDTH
    width = (pos.width - inner) / 2
    ax_a.set_position([pos.x0, pos.y0, width, pos.height])
    ax_b = fig.add_axes([pos.x0 + width + inner, pos.y0, width, pos.height], sharey=ax_a)
    axes = dict(zip(CONDITIONS, (ax_a, ax_b), strict=True))
    rows = []
    for cond, ax in axes.items():
        sub = tab[tab.condition.eq(cond)]
        N.style_axis(ax, grid="y")
        N.reference(ax, y=0)
        for dx, (name, colour, est, lo, hi) in zip((-OFFSET, OFFSET), MODELS.values(), strict=True):
            v = sub[est].to_numpy()
            assert np.all(sub[lo] <= v) and np.all(v <= sub[hi])
            ax.errorbar(
                sub.group + dx,
                v,
                yerr=np.vstack([v - sub[lo], sub[hi] - v]),
                fmt="none",
                ecolor=colour,
                elinewidth=N.LW["secondary"],
                capsize=0,
                zorder=2,
            )
            ax.plot(
                sub.group + dx, v, ls="none", zorder=3, **F.marker_style(True, colour, marker="D")
            )
            rows.append(
                pd.DataFrame(
                    {
                        "panel": "a" if cond == "cold" else "b",
                        "condition": cond,
                        "group": sub.group,
                        "group_label": GROUP_TICKS,
                        "sites": sub.n,
                        "mean_earlier_difference_pct": sub.mean_prior,
                        "model": name,
                        "reduction": v,
                        "lo": sub[lo],
                        "hi": sub[hi],
                    }
                )
            )
        ax.set_xlim(0.5, 5.5)
        ax.set_xticks(range(1, 6), GROUP_TICKS)
        ax.tick_params(axis="x", length=0)
        ax.set_xlabel(N.LABELS[f"history_group_{cond}"])
    assert (
        tab[["lower", "tree_lo"]].min().min() > -0.5 and tab[["upper", "tree_hi"]].max().max() < 3.1
    )
    ax_a.set_ylim(-0.5, 3.1)
    ax_a.set_yticks(range(0, 4))
    ax_a.set_ylabel(N.LABELS["crps_reduction"])
    ax_b.tick_params(axis="y", labelleft=False)

    # Panel letters at the top left of each half of the graphic (panels.tex style).
    top = 1 - 0.4 / HEIGHT
    fig.text(0.4 / WIDTH, top, "a", ha="left", va="top", **N.LETTER)
    fig.text((pos.x0 + width) + 1.5 / WIDTH, top, "b", ha="left", va="top", **N.LETTER)

    handles = [
        Line2D([], [], ls="none", **F.marker_style(True, c, marker="D"))
        for _, c, *_ in MODELS.values()
    ]
    N.legend_below(fig, handles, [m[0] for m in MODELS.values()])
    N.save(fig, "temperature_by_history", data=pd.concat(rows, ignore_index=True))


if __name__ == "__main__":
    main()
