"""Fig. 5 (demand under realised weather), Fig. 6b-d (value of forecasts) and Supplementary Fig. 8.

5a    weekday demand by realised air temperature, all sites and three service groups  168 x 78 mm
5b-d  irradiance, precipitation and wind, all sites, with the daytime enlarged      57, 53.5 x 53 mm
5e    demand at six times of day over the whole range of temperature                 168 x 56 mm
S9a   the same within the month                                                      168 x 46 mm
S9b   cold and hot days against days near the mean, before and after removing season  168 x 40 mm
6b,c  weekly CRPS of half-hours and of the daily maximum by inputs and service group   54 x 38 mm
6d    quantile score of the forecast 99th percentile of the daily maximum by inputs    54 x 38 mm
S8    all four variables by service group, whole day and enlarged daytime             168 x 208 mm

Fig. 6a is ``fig6_forecasts.py``. Tables: code/scripts/hospital_weather_profiles.
"""

import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.dont_write_bytecode = True
sys.path[:0] = [
    str(HERE.parent),
    str(HERE.parent / "fig3"),
    str(HERE.parent / "fig1"),
    str(HERE.parents[1] / "figure3"),
]

import numpy as np  # noqa: E402
from _current_fig45 import MEAN_DEMAND, N, axes_mm, figure, pd  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Rectangle  # noqa: E402

OUT, DATA = HERE / "out", HERE / "data"
N.OUT = OUT
LW, TICK = N.LW["secondary"], N.FONT["tick"]
COLD, HOT = N.TEMPERATURE["cold"], N.TEMPERATURE["hot"]
SD = {  # colour, line style, width, name; below the mean dashed, so the sides differ in grey
    -2: (COLD, (0, (3.2, 1.4)), LW, "2 s.d. below mean"),
    -1: ("#7FB2D9", (0, (3.2, 1.4)), LW, "1 s.d. below"),
    0: ("#6E6E6E", "-", LW, "mean"),
    1: ("#F0A27E", "-", LW, "1 s.d. above"),
    2: (HOT, "-", LW, "2 s.d. above"),
    3: ("#5C0A1A", "-", LW, "3 s.d. above"),
}
WINDOW, BOX = (8.5, 16.5), "#8A8A8A"  # enlarged daytime period, hours
GROUPS = ["All", "Acute", "Other inpatient", "Other clinical"]
SHORT = {
    "All": "all sites",
    "Acute": "acute",
    "Other inpatient": "other inpatient",
    "Other clinical": "other clinical",
}
NAMES = {
    "temperature": "Realised temperature",
    "irradiance": "Realised irradiance",
    "precipitation": "Realised precipitation",
    "wind": "Realised wind speed",
}
TINTS = {"large": "#FFFFFF", "flag": "#7DB8DE", "temperature": N.ROLE["foundation"]}
INPUTS = {
    "large": "meter readings alone",
    "flag": "with calendar",
    "temperature": "with calendar and temperature forecast",
}
BLUE = N.ROLE["foundation"]
YLABEL = "Demand (% of weekday mean)"


# Times of day from light to dark; before the morning increase dotted, evening dashed.
TIMES = {
    6: ("#A5C85A", (0, (1.0, 1.1))),
    8: ("#A5C85A", "-"),
    10: ("#3C9B55", "-"),
    12: ("#12693F", "-"),
    15: ("#052A20", "-"),
    18: ("#052A20", (0, (3.2, 1.4))),
}


def curves(ax, d):
    for k, (colour, ls, lw, _) in SD.items():
        g = d[d.sd.eq(k)].sort_values("slot")
        if len(g):
            ax.plot(
                (g.slot + 0.5) / 2, g["mean"], color=colour, ls=ls, lw=lw, zorder=4 if k == 0 else 3
            )


def profile(ax, d, title, ylim=(40, 205), ticks=(50, 100, 150, 200)):
    N.style_axis(ax)
    curves(ax, d)
    ax.set(xlim=(0, 24), xticks=[0, 6, 12, 18, 24], ylim=ylim, yticks=ticks)
    ax.set_xticklabels(["", "06:00", "12:00", "18:00", ""])
    ax.text(
        0.03, 1.0, title, transform=ax.transAxes, va="bottom", ha="left", fontsize=N.FONT["label"]
    )


def enlarge(full, ax, d, ylim=None):
    """Second axes with the boxed daytime period of ``full``; limits in steps of 5 points."""
    v = d[(d.slot + 0.5).div(2).between(WINDOW[0] - 0.3, WINDOW[1] + 0.3)]["mean"]
    lo, hi = ylim or (5 * np.floor((v.min() - 1) / 5), 5 * np.ceil((v.max() + 1) / 5))
    curves(ax, d)
    step = next(s for s in (5, 10, 20, 50) if (hi - lo) / s <= 4)
    ax.set(
        xlim=WINDOW,
        ylim=(lo, hi),
        yticks=np.arange(step * np.ceil(lo / step), hi + 0.1, step),
        xticks=[9, 12, 15],
    )
    ax.set_xticklabels(["09:00", "12:00", "15:00"])
    ax.tick_params(labelsize=TICK, length=2, width=N.LW["tick"])
    for s in ax.spines.values():
        s.set(visible=True, color=BOX, linewidth=N.LW["axis"])
    full.add_patch(
        Rectangle(
            (WINDOW[0], lo),
            WINDOW[1] - WINDOW[0],
            hi - lo,
            fill=False,
            ec=BOX,
            lw=N.LW["axis"],
            zorder=5,
        )
    )


def key(fig, y, levels):
    handles = [Line2D([], [], color=SD[k][0], ls=SD[k][1], lw=SD[k][2]) for k in levels]
    fig.legend(
        handles,
        [SD[k][3] for k in levels],
        loc="lower center",
        bbox_to_anchor=(0.5, y),
        ncol=len(levels),
        frameon=False,
        borderpad=0,
        fontsize=TICK,
        handlelength=2.2,
        handletextpad=0.5,
        columnspacing=1.4,
    )


def temperature(p):
    """All sites and the three service groups, two by two."""
    height, left, bottom, top = 78.0, 11.5, 12.5, 4.5
    across, down = 7.0, 2.5
    w = (168 - left - 1.5 - across) / 2
    h = (height - bottom - 2 * top - down) / 2
    fig = figure(168.0, height)
    for i, g in enumerate(GROUPS):
        row, column = divmod(i, 2)
        ax = axes_mm(fig, left + column * (w + across), bottom + (1 - row) * (h + top + down), w, h)
        d = p[p.variable.eq("temperature") & p.group.eq(g)]
        profile(ax, d, f"{NAMES['temperature']}, {SHORT[g]}")
        if column:
            ax.tick_params(labelleft=False)
        if row:
            ax.set_xlabel("Local time", labelpad=1.5)
        else:
            ax.tick_params(labelbottom=False)
    fig.text(
        1.8 / 168,
        (bottom + (height - bottom - top) / 2) / height,
        YLABEL,
        rotation=90,
        ha="center",
        va="center",
        fontsize=N.FONT["label"],
    )
    key(fig, 0.3 / height, list(SD))
    N.save(fig, "weather_temperature", data=p[p.variable.eq("temperature")].round(4))


def response(days, name):
    """Demand at selected times of day by realised temperature, all sites and each group."""
    d = pd.read_csv(DATA / "temperature_response.csv")
    d = d[d.days.eq(days) & d.hour.isin(TIMES) & d.sd.between(-2, 2)]
    height, left, gap, bottom = (56.0 if days == "all days" else 46.0), 11.5, 5.0, 12.5
    h = height - bottom - 5.0
    w = (168 - left - 1.5 - 3 * gap) / 4
    fig = figure(168.0, height)
    for i, g in enumerate(GROUPS):
        ax = axes_mm(fig, left + i * (w + gap), bottom, w, h)
        N.style_axis(ax)
        ax.axvline(0, **N.REFERENCE_LINE)
        for hour, (colour, ls) in TIMES.items():
            v = d[d.group.eq(g) & d.hour.eq(hour)].sort_values("sd")
            assert len(v) == 9  # every half standard deviation, no gaps
            ax.fill_between(v.sd, v.lo95, v.hi95, color=colour, alpha=0.18, lw=0, zorder=2)
            ax.plot(v.sd, v["mean"], color=colour, ls=ls, lw=LW, zorder=3)
        ax.set(xlim=(-2.1, 2.1), xticks=range(-2, 3), ylim=(55, 205), yticks=[100, 150, 200])
        ax.set_xticklabels(["−2", "−1", "0", "1", "2"])
        if i:
            ax.tick_params(labelleft=False)
        title = SHORT[g][0].upper() + SHORT[g][1:]
        ax.text(0.03, 1.0, title, transform=ax.transAxes, va="bottom", fontsize=N.FONT["label"])
    fig.text(
        (left + (168 - left - 1.5) / 2) / 168,
        6.2 / height,
        "Realised temperature (s.d. from mean)",
        ha="center",
        va="center",
        fontsize=N.FONT["label"],
    )
    fig.text(
        1.8 / 168,
        (bottom + h / 2) / height,
        YLABEL,
        rotation=90,
        ha="center",
        va="center",
        fontsize=N.FONT["label"],
    )
    fig.legend(
        [Line2D([], [], color=c, ls=ls, lw=LW) for c, ls in TIMES.values()],
        [f"{hour:02d}:00" for hour in TIMES],
        loc="lower center",
        bbox_to_anchor=(0.5, 0.3 / height),
        ncol=len(TIMES),
        frameon=False,
        borderpad=0,
        fontsize=TICK,
        handlelength=2.2,
        handletextpad=0.5,
        columnspacing=1.6,
    )
    N.save(fig, name, data=d.round(3))


def single(p, v):
    """Same axes in all three panels; only the first carries the label of the vertical axis."""
    d = p[p.variable.eq(v) & p.group.eq("All")]
    first = v == "irradiance"
    left, w, height = 11.5 if first else 8.0, 44.0, 53.0
    width = left + w + 1.5
    fig = figure(width, height)
    full = axes_mm(fig, left, 32.0, w, 17.0)
    profile(full, d, f"{NAMES[v]}, all sites", (50, 165), (50, 100, 150))
    ax = axes_mm(fig, left, 8.0, w, 19.0)
    enlarge(full, ax, d)
    ax.set_xlabel("Local time", labelpad=1.5)
    if first:
        fig.text(
            1.8 / width,
            28.5 / height,
            YLABEL,
            rotation=90,
            ha="center",
            va="center",
            fontsize=N.FONT["label"],
        )
    N.save(fig, f"weather_{v}", data=p[p.variable.eq(v)].round(4))


def by_group(p):
    """Supplementary figure: each variable by service group, whole day and enlarged daytime."""
    height, left, gap, h = 208.0, 11.5, 8.0, 15.8
    w = (168 - left - 1.5 - 3 * gap) / 4
    fig = figure(168.0, height)
    for i, v in enumerate(NAMES):
        top = height - 6.6 - i * (2 * h + 17.2)
        for j, g in enumerate(GROUPS):
            d = p[p.variable.eq(v) & p.group.eq(g)]
            full = axes_mm(fig, left + j * (w + gap), top - h, w, h)
            profile(full, d, f"{NAMES[v]},\n{SHORT[g]}")
            enlarge(full, axes_mm(fig, left + j * (w + gap), top - 2 * h - 4.6, w, h), d)
    fig.text(
        (left + (168 - left - 1.5) / 2) / 168,
        9.0 / height,
        "Local time",
        ha="center",
        va="center",
        fontsize=N.FONT["label"],
    )
    fig.text(
        1.8 / 168,
        (height + 8) / 2 / height,
        YLABEL,
        rotation=90,
        ha="center",
        va="center",
        fontsize=N.FONT["label"],
    )
    key(fig, 0.3 / height, list(SD))
    N.save(fig, "weather_profiles_groups", data=p.round(4))


def mark(run, line=False):
    ms = N.MARKER * N.MARKER_SCALE["D"]
    return Line2D(
        [],
        [],
        color=BLUE,
        ls="-" if line else "none",
        lw=LW,
        marker="D",
        ms=ms,
        mfc=TINTS[run],
        mec=BLUE,
        mew=N.OPEN_EDGE,
    )


def value_axes():
    fig = figure(54.0, 38.0)
    ax = axes_mm(fig, 11.5, 9.5, 41.0, 26.5)
    N.style_axis(ax)
    return fig, ax


def inputs_key():
    fig = figure(168.0, 4.0)
    fig.legend(
        [mark(r) for r in INPUTS],
        list(INPUTS.values()),
        loc="center",
        ncol=3,
        frameon=False,
        borderpad=0,
        fontsize=TICK,
        handletextpad=0.3,
        columnspacing=2.0,
    )
    N.save(fig, "weather_inputs_key")


def scores(table, name, ylabel, ylim, ticks):
    fig, ax = value_axes()
    for x, g in enumerate(GROUPS):
        for k, run in enumerate(INPUTS):
            r = table[table.service.eq(g) & table.run.eq(run)].iloc[0]
            at = x + (k - 1) * 0.22
            ax.vlines(at, r.lo95, r.hi95, color=BLUE, lw=LW, zorder=2)
            m = mark(run)
            ax.plot(
                at,
                r.crps_pct,
                ls="none",
                marker="D",
                ms=m.get_markersize(),
                mfc=TINTS[run],
                mec=BLUE,
                mew=N.OPEN_EDGE,
                zorder=3,
            )
    ax.set(xlim=(-0.5, 3.5), xticks=range(4), ylim=ylim, yticks=ticks, ylabel=ylabel)
    ax.set_xticklabels(["all", "acute", "other\ninpatient", "other\nclinical"], linespacing=0.95)
    N.save(fig, name, data=table.round(4))


def latitude():
    """Demand by daily mean temperature in the latitude thirds of the geography section."""
    d = pd.read_csv(DATA / "latitude_temperature.csv").query("version == 'observed'")
    fig = figure(81.0, 48.0)
    ax = axes_mm(fig, 11.5, 13.0, 68.0, 34.0)
    N.style_axis(ax)
    lines = {
        "northern": ("#01665E", "-"),
        "middle": ("#9A9A9A", "-"),
        "southern": ("#8C510A", (0, (3.2, 1.4))),
    }
    for band, (colour, ls) in lines.items():
        g = d[d.band.eq(band)].sort_values("temperature")
        ax.fill_between(g.temperature, g.low, g.high, color=colour, alpha=0.18, lw=0, zorder=1)
        ax.plot(g.temperature, g["mean"], color=colour, ls=ls, lw=LW, zorder=3)
    ax.set(
        xlim=(-0.5, 24.5),
        xticks=[0, 5, 10, 15, 20],
        ylim=(75, 155),
        yticks=[80, 100, 120, 140],
        ylabel=YLABEL,
    )
    ax.set_xlabel("Daily mean temperature (°C)", labelpad=1.5)
    fig.legend(
        [Line2D([], [], color=c, ls=ls, lw=LW) for c, ls in lines.values()],
        [f"{b} third" for b in lines],
        loc="lower center",
        bbox_to_anchor=(0.55, 0.0),
        ncol=3,
        frameon=False,
        borderpad=0,
        fontsize=TICK,
        columnspacing=1.5,
        handlelength=1.8,
    )
    N.save(fig, "weather_latitude", data=d.round(3))


def season():
    """Cold and hot days against days near the mean temperature, all days and within the month."""
    a = pd.read_csv(DATA / "adjusted.csv").query("variable == 'temperature'")
    fig = figure(168.0, 40.0)
    width = (168.0 - 11.5 - 1.5 - 9.0) / 2
    for j, (sd, title, colour) in enumerate(
        ((-2, "Realised temperature 2 s.d. below mean", COLD), (2, "Realised temperature 2 s.d. above mean", HOT))
    ):
        ax = axes_mm(fig, 11.5 + j * (width + 9.0), 9.5, width, 26.0)
        N.style_axis(ax)
        ax.axhline(0, **N.REFERENCE_LINE)
        for x, g in enumerate(GROUPS):
            for how, dx, fc in (("none", -0.1, "#FFFFFF"), ("season", 0.1, colour)):
                r = a[a.group.eq(g) & a.adjusted_for.eq(how) & a.sd.eq(sd)].iloc[0]
                ax.vlines(x + dx, r.lo95, r.hi95, color=colour, lw=LW, zorder=2)
                ax.plot(
                    x + dx,
                    r.difference_pp,
                    "o",
                    ms=4.0,
                    mfc=fc,
                    mec=colour,
                    mew=N.OPEN_EDGE,
                    zorder=3,
                )
        ax.set(xlim=(-0.5, 3.5), xticks=range(4), ylim=(-15, 45), yticks=[0, 20, 40])
        ax.set_xticklabels(["all", "acute", "other inpatient", "other clinical"])
        ax.text(0, 1.03, title, transform=ax.transAxes, va="bottom", fontsize=N.FONT["label"])
        if j == 0:
            ax.set_ylabel("Difference in demand (points)")
    fig.legend(
        [
            Line2D([], [], ls="none", marker="o", ms=4.0, mfc=c, mec="#000000", mew=N.OPEN_EDGE)
            for c in ("#FFFFFF", "#000000")
        ],
        ["all days", "within the same month"],
        loc="lower center",
        bbox_to_anchor=(0.5, 0.0),
        ncol=2,
        frameon=False,
        borderpad=0,
        fontsize=TICK,
        columnspacing=1.8,
        handletextpad=0.3,
    )
    N.save(fig, "weather_season", data=a.round(3))


def percentile_score():
    """Quantile score of the forecast 99th percentile of the daily peak, lower is better."""
    e = pd.read_csv(DATA / "loss99_inputs.csv")
    e = e[e.day.ne("all")].astype({"day": int})
    fig, ax = value_axes()
    for k, run in enumerate(INPUTS):
        g = e[e.run.eq(run)].sort_values("day")
        x = g.day + (k - 1) * 0.13
        ax.vlines(x, g.lo95, g.hi95, color=BLUE, lw=LW, zorder=2)
        ax.plot(
            x,
            g.score_pct,
            color=BLUE,
            lw=LW,
            marker="D",
            ms=mark(run).get_markersize(),
            mfc=TINTS[run],
            mec=BLUE,
            mew=N.OPEN_EDGE,
            zorder=3,
        )
    ax.set(
        xlim=(0.6, 7.4),
        xticks=range(1, 8),
        ylim=(0, 4.4),
        yticks=[0, 1, 2, 3, 4],
        xlabel="Day after issue",
    )
    ax.set_ylabel(f"Score of 99th percentile\n({MEAN_DEMAND})", linespacing=1.0)
    ax.xaxis.labelpad = 1.5
    N.save(fig, "peak_percentile_score", data=e.round(4))


def exceedance():
    e = pd.read_csv(DATA / "exceed99_inputs.csv")
    e = e[e.service.eq("All") & e.day.ne("all")].astype({"day": int})
    fig, ax = value_axes()
    ax.axhline(1, **N.REFERENCE_LINE)
    for k, run in enumerate(INPUTS):
        g = e[e.run.eq(run)].sort_values("day")
        x = g.day + (k - 1) * 0.13
        m = mark(run)
        ax.vlines(x, g.lo95, g.hi95, color=BLUE, lw=LW, zorder=2)
        ax.plot(
            x,
            g.above_pct,
            color=BLUE,
            lw=LW,
            marker="D",
            ms=m.get_markersize(),
            mfc=TINTS[run],
            mec=BLUE,
            mew=N.OPEN_EDGE,
            zorder=3,
        )
    ax.set(
        xlim=(0.6, 7.4),
        xticks=range(1, 8),
        ylim=(0, 1.4),
        yticks=[0, 0.5, 1.0],
        xlabel="Day after issue",
    )
    ax.set_ylabel("Peaks above forecast\n99th percentile (%)", linespacing=1.0)
    ax.xaxis.labelpad = 1.5
    N.save(fig, "peak_exceedance_inputs", data=e.round(4))


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    p = pd.read_csv(DATA / "profiles.csv")
    temperature(p)
    response("all days", "weather_response")
    response("same month", "weather_response_month")
    for v in ("irradiance", "precipitation", "wind"):
        single(p, v)
    by_group(p)
    half = pd.read_csv(DATA / "gains.csv").query("lead_window == 'week'")
    scores(half, "gain_half_hours", f"CRPS of half-hours\n({MEAN_DEMAND})", (7, 18), [8, 12, 16])
    peak = pd.read_csv(DATA / "peak_gains.csv").query("day == 'all'")
    scores(peak, "gain_peaks", f"CRPS of daily peak\n({MEAN_DEMAND})", (8, 30), [10, 20, 30])
    exceedance()
    percentile_score()
    season()
    latitude()
    inputs_key()
