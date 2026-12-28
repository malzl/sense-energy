"""Fig. 3c,d and Fig. 4c,d,e (user, 22 December 2026, second round).

3c  CRPS by day after issue at sites with and without reported CHP units      54 x 58 mm
3d  first-day CRPS by type of day and service group                          111 x 58 mm
4c  CRPS of the daily peak by day after issue, service group and CHP          54 x 60 mm
4d  CRPS of the daily peak against its earlier variation, one point per site   54 x 60 mm
4e  how often demand exceeds the forecast 99th percentile                      54 x 60 mm

All Chronos-3 Large, meter history alone. Marks follow Fig. 4a,b. Panels go to ``out34/``.
"""

import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE / "fig5"), str(HERE)]

import matplotlib as mpl  # noqa: E402
from _current_fig45 import MEAN_DEMAND, N, axes_mm, figure, pd  # noqa: E402
from _fig5 import CHP_STATES, F2  # noqa: E402
from matplotlib.legend_handler import HandlerTuple  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

N.OUT = HERE / "out34"
DATA = HERE / "fig4_peaks/data"
INK, BLUE = "#3A3A3A", N.ROLE["foundation"]
KEY = dict(loc="upper center", frameon=False, borderpad=0, fontsize=N.FONT["tick"])
KEY |= dict(handler_map={tuple: HandlerTuple(ndivide=1)}, handletextpad=0.4, columnspacing=0.9)
SERVICES = ["acute", "other inpatient", "other clinical"]


def frame(width, height, left=11.5, bottom=16.0, grid=None):
    fig = figure(width, height)
    ax = axes_mm(fig, left, bottom, width - left - 1.5, height - bottom - 2.5)
    N.style_axis(ax, grid=grid)
    return fig, ax


def line(ax, x, g, y, parts, colour, ls="-"):
    ax.vlines(x, g.lo95, g.hi95, color=colour, lw=N.LW["secondary"], zorder=2)
    ax.plot(x, g[y], color=colour, lw=N.LW["secondary"], ls=ls, zorder=2)
    for p in parts:
        ax.plot(
            x,
            g[y],
            ls="none",
            marker=p.get_marker(),
            ms=p.get_markersize(),
            mfc=p.get_markerfacecolor(),
            mec=p.get_markeredgecolor(),
            mew=p.get_markeredgewidth(),
            zorder=3,
        )


def days(ax):
    ax.set(xlim=(0.6, 7.4), xticks=range(1, 8), xlabel="Day after issue")


def chp():
    d = pd.read_csv(HERE / "data/24h/fig4_lead.csv")
    d = d[d.method.eq("large")].rename(columns={"crps_pct_lo95": "lo95", "crps_pct_hi95": "hi95"})
    fig, ax = frame(54.0, 58.0, grid="y")
    mark = Line2D([], [], ls="none", marker="h", ms=N.MARKER * 1.1, mfc=INK, mec=INK, mew=0)
    ring = Line2D([], [], ls="none", ms=F2.RING_SIZE, **F2.RING)
    keys = {"Reported units": (ring, mark), "Reported zero": (mark,)}
    for (state, parts), ls in zip(keys.items(), ("-", (0, (3.2, 1.6))), strict=True):
        g = d[d.group.eq(state)].sort_values("lead_day")
        assert g.sites.iloc[0] == {"Reported units": 11, "Reported zero": 46}[state]
        line(ax, g.lead_day, g, "crps_pct", parts, INK, ls)
    days(ax)
    ax.set(ylim=(0, 25), yticks=range(0, 26, 5), ylabel=f"CRPS ({MEAN_DEMAND})")
    fig.legend(
        list(keys.values()),
        ["CHP reported", "no CHP reported"],
        bbox_to_anchor=(0.55, 5.4 / 58),
        ncol=2,
        **KEY,
    )
    d = d[d.group.isin(keys)]
    N.save(
        fig,
        "accuracy_chp",
        data=d[["group", "lead_day", "sites", "crps_pct", "lo95", "hi95"]].round(4),
    )


def day_type():
    c = pd.read_csv(HERE / "data/24h/fig5c_calendar.csv")
    order = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun", "Bank holiday"]
    fig, ax = frame(111.0, 58.0, grid="y")
    handles = []
    for k, name in enumerate(SERVICES):
        g = c[c.service.eq(name.replace(" ", "_"))].set_index("target_day").loc[order]
        x = pd.Series([*range(7), 7.6], index=order) + (k - 1) * 0.16
        parts = F2.handle(name, "Reported zero")[-1:]
        line(ax, x[:7], g[:7], "crps_pct", parts, N.GROUP3[name])
        line(ax, x[7:], g[7:], "crps_pct", parts, N.GROUP3[name])
        handles.append(parts)
    ax.set(
        xlim=(-0.5, 8.25),
        xticks=[*range(7), 7.6],
        xticklabels=[*order[:7], "Bank holiday"],
        ylim=(0, 16),
        yticks=range(0, 17, 4),
        xlabel="Day of the predicted reading",
        ylabel=f"CRPS ({MEAN_DEMAND})",
    )
    fig.legend(handles, SERVICES, bbox_to_anchor=(0.55, 5.4 / 58), ncol=3, **KEY)
    keep = ["service", "target_day", "sites", "crps_pct", "lo95", "hi95"]
    N.save(fig, "accuracy_day_type", data=c[keep].round(4))


PEAKS = {
    "Acute, CHP reported": ("acute", "Reported units", "acute, CHP"),
    "Acute, no CHP reported": ("acute", "Reported zero", "acute, no CHP"),
    "Other inpatient": ("other inpatient", "Reported zero", "other inpatient"),
    "Other clinical": ("other clinical", "Reported zero", "other clinical"),
}


def peak_lead():
    d = pd.read_csv(DATA / "peak_by_day.csv")
    fig, ax = frame(54.0, 60.0)
    handles = []
    for k, (group, (service, state, _)) in enumerate(PEAKS.items()):
        g = d[d.group.eq(group)]
        parts = F2.handle(service, state)
        line(ax, g.day + (k - 1.5) * 0.07, g, "crps_pct", parts, N.GROUP3[service])
        handles.append(parts)
    days(ax)
    ax.set(ylim=(0, 45), yticks=range(0, 41, 10), ylabel=f"CRPS of daily peak ({MEAN_DEMAND})")
    names = [v[2] for v in PEAKS.values()]
    order = [0, 1, 2, 3]
    fig.legend(
        [handles[i] for i in order],
        [names[i] for i in order],
        bbox_to_anchor=(0.55, 7.6 / 60),
        ncol=2,
        labelspacing=0.35,
        **KEY,
    )
    N.save(fig, "peak_lead", data=d.round(4))


def peak_variation():
    s = pd.read_csv(HERE / "fig4_peaks/private/peak_drivers.csv")
    fig, ax = frame(54.0, 60.0)
    for z, k in enumerate((1, 0, 2)):
        for state in CHP_STATES:
            p = s[s.service.eq(k) & s.chp.eq(state)]
            if len(p):
                F2.mark(ax, p.peak_cv, p.crps, SERVICES[k], state, zorder=3 + z)
    print("ranges", s.peak_cv.min(), s.peak_cv.max(), s.crps.min(), s.crps.max())
    ax.set(
        xscale="log",
        yscale="log",
        xlim=(3, 150),
        ylim=(1.5, 100),
        xlabel="Earlier variation in daily peak (%)",
        ylabel=f"CRPS of daily peak ({MEAN_DEMAND})",
    )
    for axis, ticks in ((ax.xaxis, [5, 10, 20, 50, 100]), (ax.yaxis, [2, 5, 10, 20, 50])):
        axis.set_major_locator(mpl.ticker.FixedLocator(ticks))
        axis.set_major_formatter(mpl.ticker.FormatStrFormatter("%g"))
        axis.set_minor_locator(mpl.ticker.NullLocator())
    N.save(fig, "peak_variation")


def exceedance():
    d = pd.read_csv(DATA / "exceed99.csv").query("group == 'All'")
    fig, ax = frame(54.0, 60.0)
    ms = N.MARKER * N.MARKER_SCALE["D"]
    keys = {
        "half-hours": (
            Line2D(
                [],
                [],
                color=BLUE,
                marker="D",
                ms=ms,
                mfc=BLUE,
                mec=BLUE,
                mew=0,
                lw=N.LW["secondary"],
            ),
            "-",
        ),
        "daily peak": (
            Line2D(
                [],
                [],
                color=BLUE,
                marker="D",
                ms=ms,
                mfc=N.OPEN_FACE,
                mec=BLUE,
                mew=N.OPEN_EDGE,
                lw=N.LW["secondary"],
                ls=(0, (3.2, 1.6)),
            ),
            (0, (3.2, 1.6)),
        ),
    }
    ax.axhline(1, **N.REFERENCE_LINE)
    for k, (target, (mark, ls)) in enumerate(keys.items()):
        g = d[d.target.eq(target)]
        line(ax, g.day + (k - 0.5) * 0.12, g, "above_pct", (mark,), BLUE, ls)
    days(ax)
    ax.set(
        ylim=(0, 1.2),
        yticks=[0, 0.2, 0.4, 0.6, 0.8, 1.0],
        ylabel="Above forecast 99th percentile (%)",
    )
    fig.legend(
        [m for m, _ in keys.values()],
        list(keys),
        bbox_to_anchor=(0.55, 5.4 / 60),
        ncol=2,
        handlelength=2.2,
        **KEY,
    )
    N.save(fig, "peak_exceedance", data=d.round(4))


if __name__ == "__main__":
    for draw in (chp, day_type, peak_lead, peak_variation, exceedance):
        draw()
