"""Exploratory figures for the user, not for the article. Tables: data/ (written by code/scripts/hospital_weather_profiles).

    python figures.py            all figures into out/
"""

import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent), str(HERE.parent / "visits")]

import fig_visits as V  # noqa: E402
from matplotlib.cm import ScalarMappable  # noqa: E402
from matplotlib.colors import BoundaryNorm, ListedColormap  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

M, N, np, pd = V.M, V.N, V.np, V.pd
DATA = HERE / "data"
ROOT = HERE.parents[6]
LABEL, TICK = V.LABEL, V.TICK
INK = "#262626"
PLACE = {"England": (INK, "-", "o"), "London": ("#7B3294", "-", "s"), "North": ("#01665E", "-", "^"), "Midlands": ("#A3A3A3", "-", "D"), "South": ("#8C510A", "--", "v")}
KIND = {"acute": ("#D55E00", "o"), "mental health": ("#E69F00", "s"), "community": ("#0072B2", "D"), "non-inpatient": ("#262626", "^")}


def interval(ax, r, y, colour, marker="o", filled=True, ms=4.0):
    ax.plot([r.lo95, r.hi95], [y, y], color=colour, lw=1.0, solid_capstyle="butt", zorder=2)
    ax.plot(r.estimate, y, marker=marker, ms=ms, color=colour, mfc=colour if filled else "white", mew=0.8, mec=colour, zorder=3)


def england():
    import geopandas as gp

    g = gp.read_file(ROOT / "code/data/geo/countries_uk.geojson").to_crs(27700).set_index("CTRY24NM").geometry["England"]
    return gp.GeoSeries([g.simplify(300)], crs=27700).explode(index_parts=False).loc[lambda s: s.area > 5e6]


def maps():
    from matplotlib.patches import RegularPolygon

    d = pd.read_csv(DATA / "hexagons.csv")
    outline = england()
    show = [
        ("elec_peer", "Electricity per m² against\nsimilar sites (%)", [-60, -30, -20, -10, 0, 10, 20, 30, 60], "PuOr_r"),
        ("heat_peer", "Heating fuel per m² against\nsimilar sites (%)", [-60, -30, -20, -10, 0, 10, 20, 30, 60], "PuOr_r"),
        ("led_pct", "Floor area with\nLED lighting (%)", [0, 30, 45, 60, 75, 90, 100], "YlGnBu"),
        ("far", "Visitors from more\nthan 10 km away (%)", [20, 28, 32, 36, 40, 44, 52], "PuRd"),
    ]
    fig = M.figure(168.0, 74.0)
    for i, (m, title, edges, cmap) in enumerate(show):
        ax = M.axes_mm(fig, 1.0 + i * 42.0, 14.0, 40.0, 49.0)
        c = N.plt.get_cmap(cmap)(np.linspace(0.06, 0.94, len(edges) - 1))
        cm, norm = ListedColormap(c), BoundaryNorm(edges, len(edges) - 1)
        for r in d[d.metric.eq(m)].itertuples():
            ax.add_patch(RegularPolygon((r.hx, r.hy), 6, radius=27_000, fc=cm(norm(r.value)), ec="white", lw=0.5))
        outline.boundary.plot(ax=ax, color=INK, lw=0.4, zorder=4)
        ax.set(xlim=(75_000, 665_000), ylim=(-5_000, 665_000), aspect="equal")
        ax.axis("off")
        ax.set_title(title, fontsize=LABEL, pad=2, linespacing=1.05)
        cb = fig.colorbar(ScalarMappable(norm, cm), cax=M.axes_mm(fig, 4.0 + i * 42.0, 9.0, 34.0, 2.2), orientation="horizontal", spacing="uniform")
        cb.outline.set_linewidth(0.4)
        cb.ax.tick_params(labelsize=TICK, length=1.5, pad=1.5)
        cb.set_ticks(edges[1:-1:2] if len(edges) > 7 else edges[1:-1])
    N.save(fig, "maps", credit=V.CREDIT)


def places():
    d = pd.read_csv(DATA / "efficiency_places.csv")
    d = d[d.controls.eq("same type and size")].set_index(["comparison", "metric", "year"])
    groups = (["electricity per m2 (%)", "heat per m2 (%)"], ["LED lighting (points)", "sites with a heat pump (points)", "sites reporting overheating (points)", "peak as share of capacity (points)"])
    names = {"electricity per m2 (%)": "electricity per m²", "heat per m2 (%)": "heating fuel per m²", "LED lighting (points)": "LED lighting", "sites with a heat pump (points)": "heat pump on site", "sites reporting overheating (points)": "overheating reported", "peak as share of capacity (points)": "peak / capacity"}
    fig = M.figure(168.0, 72.0)
    for i, (c, title) in enumerate((("London", "London against the rest"), ("North", "North against south"), ("Rural", "Rural against urban"))):
        for g, bottom, h, lim, unit in ((groups[0], 43.0, 20.0, (-38, 52), "Difference (%)"), (groups[1], 10.0, 23.0, (-19, 19), "Difference (percentage points)")):
            ax = M.axes_mm(fig, 28.0 + i * 47.0, bottom, 43.0, h)
            N.style_axis(ax)
            N.reference(ax, x=0)
            for k, m in enumerate(g):
                interval(ax, d.loc[(c, m, "2024_25")], k - 0.16, INK)
                interval(ax, d.loc[(c, m, "2025_26")], k + 0.16, INK, filled=False)
            ax.set(ylim=(len(g) - 0.5, -0.5), yticks=range(len(g)), xlim=lim)
            ax.set_yticklabels([names[m] for m in g] if i == 0 else [])
            ax.tick_params(axis="y", length=0)
            ax.set_xlabel(unit, labelpad=1.5)
            if g is groups[0]:
                ax.set_title(title, fontsize=LABEL, pad=3)
    fig.legend([Line2D([], [], marker="o", ms=4, color=INK, mfc=f, mec=INK, lw=1.0) for f in (INK, "white")], ["2024/25 return", "2025/26 return"], loc="lower center", ncol=2, frameon=False, fontsize=TICK, borderpad=0)
    N.save(fig, "places")


def time():
    d = pd.read_csv(DATA / "efficiency_time.csv")
    years = ["2022_23", "2023_24", "2024_25", "2025_26"]
    show = (("heat per m2 (%)", "Heating fuel per m²\n(change since 2022/23, %)"), ("electricity per m2 (%)", "Electricity per m²\n(change since 2022/23, %)"), ("LED lighting (points)", "Floor area with LED\nlighting (%)"), ("sites with a heat pump (points)", "Sites with a heat\npump (%)"))
    fig = M.figure(168.0, 56.0)
    for i, (m, title) in enumerate(show):
        ax = M.axes_mm(fig, 8.0 + i * 41.5, 14.0, 34.0, 33.0)
        N.style_axis(ax)
        for p, (c, ls, mk) in PLACE.items():
            s = d[d.metric.eq(m) & d.place.eq(p)].set_index("year").loc[years]
            v = s.estimate if i < 2 else s.level
            ax.plot(range(4), v, color=c, ls=ls, lw=1.6 if p == "England" else 1.0, marker=mk, ms=3.4, mew=0, zorder=4 if p == "England" else 3)
            if p == "England":
                o = 0 if i < 2 else s.level.iloc[0]
                ax.fill_between(range(4), s.lo95 + o, s.hi95 + o, color=c, alpha=0.13, lw=0)
        if i < 2:
            N.reference(ax, y=0)
        ax.set(xticks=range(4), xlim=(-0.2, 3.2))
        ax.set_xticklabels(["22/23", "23/24", "24/25", "25/26"])
        ax.set_title(title, fontsize=LABEL, pad=3)
    fig.text(0.5, 6.0 / 56, "Year of the estates return", ha="center", fontsize=LABEL)
    fig.legend([Line2D([], [], color=c, ls=ls, marker=mk, ms=3.4, mew=0, lw=1.2) for c, ls, mk in PLACE.values()], list(PLACE), loc="lower center", ncol=5, frameon=False, fontsize=TICK, borderpad=0)
    N.save(fig, "time")


def groups():
    d = pd.read_csv(DATA / "efficiency_groups.csv")
    d = d[~d.group.str.contains("minus")]
    bys = [("official rating (DEC)", ["A to C", "D", "E to G"], "Official energy rating"), ("electricity against peers (ERIC)", ["low use", "middle", "high use"], "Electricity against\nsimilar sites")]
    show = (("cold", "Demand per °C below\n12 °C (% of mean)"), ("hot", "Demand per °C above\n18 °C (% of mean)"), ("crps", "CRPS, history only\n(% of mean demand)"))
    fig = M.figure(168.0, 58.0)
    for j, (o, title) in enumerate(show):
        ax = M.axes_mm(fig, 28.0 + j * 48.0, 9.0, 40.0, 41.0)
        N.style_axis(ax)
        y, ticks, labels = 0, [], []
        for by, order, head in bys:
            for g in order:
                interval(ax, d[d.by.eq(by) & d.outcome.eq(o) & d.group.eq(g)].iloc[0], y, INK)
                n = d[d.by.eq(by) & d.outcome.eq(o) & d.group.eq(g)].sites.iloc[0]
                ticks.append(y)
                labels.append(f"{g} ({n})")
                y += 1
            if j == 0:
                ax.text(-26.5 / 40, y - 3.75, head, transform=ax.get_yaxis_transform(), fontsize=TICK, va="center", linespacing=1.0)
            y += 1.3
        ax.set(ylim=(y - 1.6, -1.2), yticks=ticks)
        ax.set_yticklabels(labels if j == 0 else [])
        ax.tick_params(axis="y", length=0)
        if o != "crps":
            N.reference(ax, x=0)
        ax.set_title(title, fontsize=LABEL, pad=3)
        ax.set_xlabel("Mean and 95% interval", labelpad=1.5)
    N.save(fig, "groups")


def visits():
    d = pd.read_csv(DATA / "private_visits_electricity_points.csv")
    fig = M.figure(168.0, 70.0)
    for i, (x, y, xl, yl) in enumerate((("visits", "gwh", "Visits per weekday, 2024", "Electricity (GWh per year)"), ("visits_pct", "electricity_pct", "Visits against similar sites (%)", "Electricity against similar sites (%)"))):
        ax = M.axes_mm(fig, 13.0 + i * 84.0, 17.0, 68.0, 49.0)
        N.style_axis(ax)
        a, b = d[x], d[y]
        if i:
            a, b = 1 + a / 100, 1 + b / 100
        for k, (c, mk) in KIND.items():
            m = d.kind.eq(k)
            ax.plot(a[m], b[m], ls="none", marker=mk, ms=3.6, color=c, alpha=0.75, mew=0)
        ax.set(xscale="log", yscale="log", xlabel=xl, ylabel=yl)
        s, c0 = np.polyfit(np.log(a), np.log(b), 1)
        t = np.array([a.quantile(0.01), a.quantile(0.99)])
        ax.plot(t, np.exp(c0) * t**s, color=INK, lw=1.2, zorder=4)
        if i:
            ax.set(xlim=(0.12, 6), ylim=(0.12, 6))
            for setter, lab in ((ax.set_xticks, ax.set_xticklabels), (ax.set_yticks, ax.set_yticklabels)):
                setter([0.25, 0.5, 1, 2, 4])
                lab(["−75", "−50", "0", "+100", "+300"])
        else:
            ax.set_xticks([100, 1000, 10000], ["100", "1,000", "10,000"])
            ax.set_yticks([0.1, 1, 10], ["0.1", "1", "10"])
        ax.minorticks_off()
    fig.legend([Line2D([], [], ls="none", marker=mk, ms=4, color=c, mew=0) for c, mk in KIND.values()], list(KIND), loc="lower center", ncol=4, frameon=False, fontsize=TICK, borderpad=0)
    N.save(fig, "visits_electricity", credit=V.CREDIT)


def distance():
    d = pd.read_csv(DATA / "distance_correlation.csv")
    fig = M.figure(168.0, 62.0)
    style = {"temperature": ("#B2182B", "^"), "visits": (N.VISITS, "o"), "demand": (N.IMPORT, "s")}
    for i, (design, title) in enumerate((("calendar", "As observed"), ("same day", "After we removed the national mean of each day"))):
        ax = M.axes_mm(fig, 13.0 + i * 84.0, 16.0, 68.0, 39.0)
        N.style_axis(ax)
        N.reference(ax, y=0)
        for k, (c, mk) in style.items():
            s = d[d.design.eq(design) & d.series.eq(k)]
            if k == "temperature":
                s = s[s.outcome.eq("visits")]
            ax.plot(np.sqrt(s.km_from * s.km_to.clip(upper=600)).where(s.km_from > 0, 2.5), s.correlation, color=c, marker=mk, ms=3.8, mew=0, lw=1.1)
        ax.set(xscale="log", ylim=(-0.4, 1.05), xlabel="Distance between two places (km)", ylabel="Correlation of daily values" if i == 0 else "")
        ax.set_xticks([3, 10, 30, 100, 300], ["3", "10", "30", "100", "300"])
        ax.minorticks_off()
        ax.set_title(title, fontsize=LABEL, pad=3)
    fig.legend([Line2D([], [], color=c, marker=mk, ms=3.8, mew=0, lw=1.1) for c, mk in style.values()], ["realised temperature", "visits", "grid demand"], loc="lower center", ncol=3, frameon=False, fontsize=TICK, borderpad=0)
    N.save(fig, "distance", credit=V.CREDIT)


def crps():
    d = pd.read_csv(DATA / "crps_place.csv")
    d["estimate"] = d.pct
    order = ["as observed", "same services", "and same size and CHP", "and same day-to-day variation"]
    print(sorted(d.controls.unique()))
    fig = M.figure(168.0, 48.0)
    for i, (c, t) in enumerate((("southern third against northern third", "South against north"), ("London against all other sites", "London against the rest"), ("London against northern third", "London against north"))):
        ax = M.axes_mm(fig, 34.0 + i * 45.0, 10.0, 41.0, 31.0)
        N.style_axis(ax)
        N.reference(ax, x=0)
        for k, o in enumerate(order):
            interval(ax, d[d.comparison.eq(c) & d.controls.eq(o)].iloc[0], k, INK)
        ax.set(ylim=(3.5, -0.5), yticks=range(4), xlim=(-42, 42), xlabel="Difference in CRPS (%)")
        ax.set_yticklabels(["as observed", "same services", "also size and CHP", "also day-to-day\nvariation"] if i == 0 else [])
        ax.tick_params(axis="y", length=0)
        ax.set_title(t, fontsize=LABEL, pad=3)
    N.save(fig, "crps")


if __name__ == "__main__":
    N.OUT = HERE / "out"
    for f in [globals()[k] for k in sys.argv[1:]] or [maps, places, time, groups, visits, distance, crps]:
        f()
