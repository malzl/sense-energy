"""Supplementary panels: CRPS by lead day and reported generation, increase against variability.

``data/24h/fig4_lead.csv`` and the private site table of the brief (``fig4_site_changes.csv``).
Hexagons stand for all services together, so the circle, square and triangle stay with the groups.
"""

import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent / "fig5"), str(HERE.parent)]

import matplotlib as mpl  # noqa: E402
from _current_fig45 import (  # noqa: E402
    HALF,
    MEAN_DEMAND,
    N,
    axes_mm,
    data_dir,
    figure,
    pd,
    use_out,
)
from _fig5 import CHP_STATES, F2, GROUP, private_dir  # noqa: E402
from matplotlib.legend_handler import HandlerTuple  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

use_out(HERE)
HEIGHT, INK = 56.0, "#3A3A3A"
AX = (13.0, 15.2, HALF - 15.5, HEIGHT - 17.2)
NAMES = {
    "Reported units": "CHP units reported",
    "Reported zero": "none reported",
    "Unknown": "not known",
}
KEY = dict(frameon=False, handletextpad=0.5, columnspacing=1.0, loc="upper center", ncol=3)


def hexagon(state):
    open_ = state == "Unknown"
    face = N.OPEN_FACE if open_ else INK
    m = Line2D(
        [],
        [],
        ls="none",
        marker="h",
        ms=N.MARKER * 1.1,
        mfc=face,
        mec=INK,
        mew=N.OPEN_EDGE if open_ else 0,
    )
    ring = Line2D([], [], ls="none", ms=F2.RING_SIZE, **F2.RING)
    return (ring, m) if state == "Reported units" else (m,)


def generation():
    d = pd.read_csv(data_dir("24h") / "fig4_lead.csv")
    d = d[d.method.eq("large") & d.group.isin(CHP_STATES)]
    assert d.groupby("group").sites.first().reindex(CHP_STATES).tolist() == [11, 46, 20]
    fig = figure(HALF, HEIGHT)
    ax = axes_mm(fig, *AX)
    N.style_axis(ax)
    for k, state in enumerate(CHP_STATES):
        g = d[d.group.eq(state)].sort_values("lead_day")
        x = g.lead_day + (k - 1) * 0.1
        ls = {"Reported units": "-", "Reported zero": (0, (3.2, 1.6)), "Unknown": (0, (1.0, 1.2))}[
            state
        ]
        ax.plot(x, g.crps_pct, color=INK, lw=N.LW["reference"], ls=ls, zorder=2)
        ax.vlines(x, g.crps_pct_lo95, g.crps_pct_hi95, color=INK, lw=N.LW["secondary"], zorder=2)
        for part in hexagon(state):
            ax.plot(
                x,
                g.crps_pct,
                ls="none",
                marker=part.get_marker(),
                ms=part.get_markersize(),
                mfc=part.get_markerfacecolor(),
                mec=part.get_markeredgecolor(),
                mew=part.get_markeredgewidth(),
                zorder=3,
            )
    ax.set(
        xlim=(0.6, 7.4),
        ylim=(0, 25),
        xticks=range(1, 8),
        yticks=range(0, 26, 5),
        xlabel="Lead day",
        ylabel=f"CRPS ({MEAN_DEMAND})",
    )
    fig.legend(
        [hexagon(s) for s in CHP_STATES],
        [NAMES[s] for s in CHP_STATES],
        bbox_to_anchor=(0.5, (N.LEGEND_ROW + 0.3) / HEIGHT),
        bbox_transform=fig.transFigure,
        handler_map={tuple: HandlerTuple(ndivide=1)},
        **KEY,
    )
    N.save(
        fig,
        "errors_generation",
        data=d[["group", "lead_day", "sites", "crps_pct", "crps_pct_lo95", "crps_pct_hi95"]].round(
            4
        ),
    )


def variation():
    s = pd.read_csv(private_dir("24h") / "fig4_site_changes.csv")
    assert len(s) == 77 and s.increase_pp.min() > 0
    group = s.group.map(lambda g: GROUP.get(g, g))
    fig = figure(HALF, HEIGHT)
    ax = axes_mm(fig, *AX)
    N.style_axis(ax)
    for z, g in enumerate(["other inpatient", "acute", "other clinical"]):
        for state in CHP_STATES:
            p = s[group.eq(g) & s.chp.eq(state)]
            if len(p):
                F2.mark(ax, p.earlier_cv_pct, p.increase_pp, g, state, zorder=3 + z)
    ax.set(
        xscale="log",
        yscale="log",
        xlim=(3.5, 170),
        ylim=(0.2, 32),
        xlabel="Earlier variation in weekday demand (%)",
        ylabel="CRPS increase, day 1 to 7 (points)",
    )
    for axis, ticks in ((ax.xaxis, [5, 10, 20, 50, 100]), (ax.yaxis, [0.3, 1, 3, 10, 30])):
        axis.set_major_locator(mpl.ticker.FixedLocator(ticks))
        axis.set_major_formatter(mpl.ticker.FormatStrFormatter("%g"))
        axis.set_minor_locator(mpl.ticker.NullLocator())
    marks = [(F2.handle(g, "Reported zero")[-1],) for g in N.GROUP3_ORDER]
    fig.legend(
        marks,
        N.GROUP3_ORDER,
        bbox_to_anchor=(0.5, (N.LEGEND_ROW + 0.3) / HEIGHT),
        bbox_transform=fig.transFigure,
        handlelength=1.0,
        handler_map={tuple: HandlerTuple(ndivide=None)},
        **KEY,
    )
    N.save(fig, "errors_variation")


if __name__ == "__main__":
    generation()
    variation()
