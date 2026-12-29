"""Panels that differ between the shorter article (article_short) and the longer draft.

    .venv/bin/python short_figures.py [name ...]      writes out/short_<name>.pdf or out/art_<name>.pdf at print size
benchmark   CRPS by day after issue, LightGBM with the settings of article_short/BASELINES.md (private/baselines/test.csv)
mae         the same for the median forecast (supplement)
exceedance  readings above the forecast 99th percentile at one third of the text width
methods     Fig. 1e with the LightGBM forecast of the selected settings (private/baselines/example_uni.csv)
hours       change in the meter readings on the five hottest days by hour (hospital_extremes/hours_of_heat.py)
together    high risks at the same site, with the home areas of visitors (hospital_places/home_areas.py)
"""

import sys
from pathlib import Path

import article_figures as A
from article_figures import BLACK, G3, HOME, HOT, LW, F, Line2D, N, dot, inside, mark, np, pd, title
from night import STYLE

CURRENT = Path(HOME).parent / "figure_agent/current"
RING = dict(marker="o", ls="none", mfc="none", mec=BLACK, mew=0.6)


def published():
    """Modules of the old Figs. 3 and 4, imported read-only."""
    for p in (CURRENT, CURRENT / "fig5", CURRENT / "fig3_benchmark"):
        if str(p) not in sys.path:
            sys.path.insert(0, str(p))
    out = N.OUT
    import fig3
    import figures34

    N.OUT = out
    return fig3, figures34


def benchmark_scores(fig3):
    """Published scores of the other methods, new scores of LightGBM."""
    s = fig3.scores(fig3.METHODS)
    t = pd.read_csv(HOME / "private/baselines/test.csv").query(
        "arm == 'uni' and reference != reference and lead != 'week'"
    )
    assert len(t) == 7 and t.readings.sum() == 9_584_082
    new = pd.DataFrame(
        dict(
            day=t.lead.str[4:].astype(int),
            crps_pct=t.crps,
            crps_lo95=t.crps_lo,
            crps_hi95=t.crps_hi,
            mae_pct=t.error,
        )
    )
    new.index = pd.Index(["cpu_uni"] * 7, name="method")
    return pd.concat([s.drop("cpu_uni"), new])


def redraw(kind, name):
    fig3, _ = published()
    save = N.save
    N.save = lambda fig, _, **kw: save(fig, name)
    try:
        getattr(fig3, kind)(benchmark_scores(fig3), fig3.METHODS)
    finally:
        N.save = save


def benchmark():
    redraw("crps", "short_benchmark")


def mae():
    redraw("mae", "short_mae")


def methods():
    """Fig. 1e with the original code; only the fitted model is replaced."""
    folder = CURRENT / "fig1"
    sys.path.insert(0, str(folder))
    out = N.OUT
    import fig1e_methods as M

    N.OUT = out
    new = pd.read_csv(HOME / "private/baselines/example_uni.csv")
    save, read, keep = N.save, M.pd.read_csv, M.private_csv

    def swapped(path, *args, **kw):
        d = read(path, *args, **kw)
        assert len(d) == 672 and len(new) == 336
        for c in new:
            d.loc[336:, c] = new[c].to_numpy()
        return d

    N.save = lambda fig, _, **kw: save(fig, "short_methods")
    M.pd.read_csv, M.private_csv = swapped, lambda *_: None
    try:
        M.main()
    finally:
        N.save, M.pd.read_csv, M.private_csv = save, read, keep


def exceedance():
    _, f = published()
    save, frame = N.save, f.frame
    N.save = lambda fig, _, **kw: save(fig, "short_exceedance")
    f.frame = lambda *_, **kw: frame(54.0, 58.0, **kw)
    try:
        f.exceedance()
    finally:
        N.save, f.frame = save, frame


def hours():
    """Change in the readings on the five hottest days of a summer for each hour of the day."""
    t = pd.read_csv(HOME / "hours_of_heat.csv").query("side == 'heat'")
    t = t[t.hours.str.fullmatch(r"\d\d")].assign(hour=lambda d: d.hours.astype(int) + 0.5)
    fig = F.figure(49.0, 42.0)
    ax = F.axes_mm(fig, 11.0, 10.5, 34.5, 27.5)
    N.style_axis(ax)
    ax.axhline(0, **N.REFERENCE_LINE)
    for group, g, ring in (
        ("Other clinical", G3[2], False),
        ("Other inpatient", G3[1], False),
        ("Acute, without CHP", G3[0], False),
        ("Acute, with CHP", G3[0], True),
    ):
        s, (colour, marker, filled) = t[t.group.eq(group)].sort_values("hour"), STYLE[g]
        if group != "Acute, without CHP":  # three sites: no interval
            ax.fill_between(s.hour, s.lo, s.hi, color=colour, alpha=0.15, lw=0)
        ax.plot(
            s.hour,
            s.change,
            color=colour,
            lw=LW,
            ls="-" if ring or g != G3[0] else (0, (3.2, 1.6)),
            zorder=3,
        )
        at = s[s.hour.isin([2.5, 8.5, 14.5, 20.5])]
        mark(ax, at.hour, at.change, (colour, marker, filled), ms=3.2)
        if ring:
            ax.plot(at.hour, at.change, ms=5.6, zorder=6, **RING)
    ax.set(
        xlim=(0, 24),
        xticks=[0, 6, 12, 18, 24],
        ylim=(-9, 76),
        yticks=[0, 20, 40, 60],
        xlabel="Hour of the day",
    )
    ax.set_xticklabels(["00:00", "06:00", "12:00", "18:00", "24:00"])
    ax.set_ylabel("Change in readings\n(% of mean demand)", linespacing=1.05)
    inside(ax, [(Line2D([], [], ms=5.6, **RING), "with CHP")], loc="upper left")
    title(ax, "Hottest days by hour")
    N.save(fig, "art_x_hours")


def together():
    """Share of the sites in the highest third for two or three risks; last row: home areas of the visitors of 573 hospitals."""
    t = pd.read_csv(HOME / "places/vulnerability_overlap.csv")
    h = (
        pd.read_csv(HOME / "places/home_areas_overlap.csv")
        .query("measure == 'both high (%)' and people == 'home areas of visitors'")
        .set_index("heat")
    )
    order = [
        ("heat and building", "heat and buildings"),
        ("building and people", "buildings and people"),
        ("heat and people", "heat and people"),
        ("all three", "all three"),
    ]
    fig = F.figure(70.0, 40.0)
    ax = F.axes_mm(fig, 27.0, 8.5, 41.5, 27.5)
    N.style_axis(ax)
    for q, (v, filled) in enumerate((("hot days", True), ("warm nights", False))):
        s = (
            t[t.heat.eq(v)]
            .set_index("overlap")
            .reindex([k for k, _ in order])[["share", "lo", "hi", "chance"]]
        )
        s.loc["home"] = [h.value[v], h.lo[v], h.hi[v], 100 / 9]
        A.forest(ax, np.arange(5) + (q - 0.5) * 0.3, s, "share", HOT, filled)
    ax.vlines(s.chance, np.arange(5) - 0.38, np.arange(5) + 0.38, color=BLACK, lw=1.0)
    ax.set(
        ylim=(4.5, -0.5),
        yticks=range(5),
        xlim=(0, 22),
        xticks=[0, 5, 10, 15, 20],
        xlabel="Share of the sites (%)",
    )
    ax.set_yticklabels(
        [v for _, v in order] + ["heat and home\nareas of visitors"], linespacing=0.95
    )
    ax.tick_params(axis="y", length=0)
    inside(
        ax,
        [
            dot(HOT, "hot days"),
            dot(HOT, "warm nights", face="white"),
            (Line2D([], [], color=BLACK, ls="none", marker="|", ms=7, mew=1.0), "by chance"),
        ],
        loc="lower right",
    )
    title(ax, "High risks at the same site")
    N.save(fig, "art_v_together")


if __name__ == "__main__":
    for name in sys.argv[1:] or ["benchmark", "mae", "methods", "exceedance", "hours", "together"]:
        globals()[name]()
