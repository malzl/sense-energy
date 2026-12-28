"""Figure 7b,c: demand and visits by realised temperature, and electricity against visits across hospitals.

``conditions`` (snow, rain, wind) was panel c until 22 December 2026, 21:10 UTC; the numbers are now in the text.

Replaces the box version of 7b (middle halves of 23 sites, read as confidence intervals by the user) and the
panels on repeated improvement and forecast changes (now only in Supplementary Tables 15 and 16).
Numbers: ``../explore/data/weather_curves.csv`` and ``weather_conditions.csv`` from
``code/scripts/hospital_weather_profiles/visits_national.py curves | conditions``.
"""

import fig_visits as V
from matplotlib.lines import Line2D

M, N, F, pd = V.M, V.N, V.F, V.pd
DATA = V.HERE.parent / "explore/data"
SERIES = (("demand", N.IMPORT, "grid demand"), ("visits", N.VISITS, "visits"))
W, H = 81.0, 52.0


def temperature():
    d = pd.read_csv(DATA / "weather_curves.csv")
    fig = M.figure(W, H)
    ax = M.axes_mm(fig, 12.5, 10.5, 66.5, 39.5)
    N.style_axis(ax)
    N.reference(ax, y=0)
    for name, colour, _ in SERIES:
        s = d[d.outcome.eq(name)]
        ax.fill_between(s.temperature, s.lo95, s.hi95, color=colour, alpha=0.22, lw=0, zorder=2)
        ax.plot(s.temperature, s.pct, color=colour, lw=1.2, marker="o", ms=2.8, mew=0, zorder=3)
    ax.set(xlim=(-2.5, 24), xticks=range(0, 25, 5), ylim=(-10, 25), yticks=range(-10, 26, 5), xlabel="Realised daily mean temperature (°C)", ylabel="Difference from days\nat 12–15 °C (%)")
    ax.yaxis.set_label_coords(-0.105, 0.5)
    N.save(fig, "visits_temperature", data=d, credit=V.CREDIT)


def conditions():
    d = pd.read_csv(DATA / "weather_conditions.csv")
    rows = [("snowfall ≥1 mm", "snowfall\n≥1 mm"), ("rain ≥10 mm", "rain\n≥10 mm"), ("wind ≥8 m/s", "wind\n≥8 m/s")]
    d = d[d.design.eq("as observed")].set_index(["condition", "outcome"])
    fig = M.figure(W, H)
    ax = M.axes_mm(fig, 14.5, 10.5, 64.5, 39.5)
    N.style_axis(ax)
    N.reference(ax, x=0)
    for i, (key, _) in enumerate(rows):
        for (name, colour, _), shift in zip(SERIES, (-0.13, 0.13), strict=True):
            r = d.loc[(key, name)]
            ax.plot([r.lo95, r.hi95], [i + shift] * 2, color=colour, lw=1.1, solid_capstyle="butt", zorder=2)
            ax.plot(r.pct, i + shift, marker="o", ms=4.2, color=colour, mew=0, zorder=3)
    ax.set(ylim=(2.5, -0.5), yticks=range(3), xlim=(-5, 12.5), xticks=[-5, 0, 5, 10], xlabel="Difference from other days (%)")
    ax.set_yticklabels([r[1] for r in rows], linespacing=1.15)
    ax.tick_params(axis="y", length=0)
    N.save(fig, "visits_conditions", data=d.reset_index(), credit=V.CREDIT)


INK = "#262626"


def hospitals():
    d = pd.read_csv(DATA / "visits_hospital_groups.csv")
    assert d.areas.min() >= 20 and d.trusts.min() >= 5  # groups only, never single hospitals
    fig = M.figure(W, H)
    ax = M.axes_mm(fig, 14.5, 10.5, 64.5, 39.5)
    N.style_axis(ax)
    N.reference(ax, y=1)
    for name, fill in (("all", INK), ("similar", "white")):
        s = d[d["sample"].eq(name)]
        ax.plot(s.visits, s.estimate, color=INK, lw=0.8, ls="-" if name == "all" else "--", zorder=2)
        ax.vlines(s.visits, s.lo95, s.hi95, color=INK, lw=1.0, zorder=3)
        ax.plot(s.visits, s.estimate, ls="none", marker="o", ms=4.2, mfc=fill, mec=INK, mew=0.8, zorder=4)
    ticks = [0.1, 0.3, 1, 3, 10]
    ax.set(xscale="log", yscale="log", xlim=(0.07, 15), ylim=(0.07, 15), xlabel="Weekday visits (multiple of average)", ylabel="Annual electricity use\n(multiple of average)")
    ax.set_xticks(ticks, [f"{t:g}" for t in ticks])
    ax.set_yticks(ticks, [f"{t:g}" for t in ticks])
    ax.minorticks_off()
    ax.yaxis.set_label_coords(-0.115, 0.5)
    N.save(fig, "visits_hospitals", data=d, credit=V.CREDIT)


def key():
    """One strip under b and c: series of b under b, comparisons of c under c."""
    fig = M.figure(168.0, 4.5)
    style = dict(loc="center", ncol=2, frameon=False, borderpad=0, fontsize=V.TICK, handlelength=2.0, columnspacing=1.8)
    marks = [Line2D([], [], color=c, lw=1.2, marker="o", ms=3.4, mew=0) for _, c, _ in SERIES]
    fig.add_artist(fig.legend(marks, [k for _, _, k in SERIES], bbox_to_anchor=((12.5 + 33.25) / 168, 0.5), **style))
    marks = [Line2D([], [], color=INK, lw=0.8, ls=ls, marker="o", ms=4.0, mfc=f, mec=INK, mew=0.8) for f, ls in ((INK, "-"), ("white", "--"))]
    fig.legend(marks, ["no adjustment", "adjusted for site type, size and CHP"], bbox_to_anchor=((87.0 + 14.5 + 32.25) / 168, 0.5), **style)
    N.save(fig, "visits_pair_key", credit=V.CREDIT)


if __name__ == "__main__":
    N.OUT = V.HERE / "out"
    temperature()
    hospitals()
    key()
