"""Panels on the heat of cities (c_*), buildings in bad condition (b_*) and the detail of temperature (t_*).

    .venv/bin/python city_figures.py [name ...]      writes out/city_<name>.pdf at print size
Data: hospital_places/city_heat.py, estates/bad_condition.py, hospital_extremes/local_heat.py. No panel shows a single hospital.
"""

import sys

import matplotlib.pyplot as plt
from night import HOME, LABEL, LW, STYLE, TICK, F, Line2D, N, mark, np, pd, title
from panels import COLD, HOT
from report_figures import BLACK, BLUE, GREY, dot, inside

PLACES = HOME / "places"
TOWNS = {
    "London": (51.51, -0.12),
    "Birmingham": (52.48, -1.90),
    "Manchester": (53.48, -2.24),
    "Leeds": (53.80, -1.55),
    "Newcastle": (54.97, -1.61),
    "Bristol": (51.45, -2.59),
}
NIGHT, LIGHT = "#6A3D9A", "#B9A3CF"


def data(name):
    return pd.read_csv(PLACES / f"{name}.csv")


def bar(fig, c, box, label, ticks, extend="max"):
    cb = fig.colorbar(
        c, cax=F.axes_mm(fig, *box), orientation="horizontal", ticks=ticks, extend=extend
    )
    cb.set_label(label, fontsize=LABEL, labelpad=1.0)
    cb.outline.set_linewidth(N.LW["axis"] * 0.8)
    cb.ax.minorticks_off()
    cb.ax.tick_params(labelsize=TICK, length=1.5, width=N.LW["tick"], pad=1.0)


def c_maps():
    from main_figure import england

    with np.load(PLACES / "city_maps.npz") as z:
        m = {k: z[k] for k in z.files}
    eng = england()
    x0, y0, x1, y1 = eng.total_bounds
    pad, w = 6000, 38.0
    h = w * (y1 - y0 + 2 * pad) / (x1 - x0 + 2 * pad)
    X, Y = (np.r_[v - 0.5, v[-1] + 0.5] * 1000 for v in (m["x"], m["y"]))
    fig = F.figure(168.0, h + 16.5)
    kinds = [("warm_era5", "Warm nights, 25 km weather data", "magma_r", (0, 45), [0, 20, 40], "Nights in a summer"), ("warm", "Warm nights, with city heat", "magma_r", (0, 45), [0, 20, 40], "Nights in a summer"),
             ("hot", "Hot days, with city heat", "YlOrRd", (0, 28), [0, 10, 20], "Days in a summer"), ("surface_night", "Surface at night, satellite", "magma_r", (8, 15), [8, 11, 14], "Mean temperature (°C)")]  # fmt: skip
    for k, (name, text, cmap, lim, ticks, label) in enumerate(kinds):
        ax = F.axes_mm(fig, 1.0 + k * 42.5, 12.0, w, h)
        c = ax.pcolormesh(
            X,
            Y,
            np.ma.masked_invalid(m[name]),
            cmap=plt.get_cmap(cmap),
            vmin=lim[0],
            vmax=lim[1],
            rasterized=True,
        )
        eng.boundary.plot(ax=ax, color="#1A1A1A", linewidth=0.3)
        ax.set(xlim=(x0 - pad, x1 + pad), ylim=(y0 - pad, y1 + pad), aspect="equal")
        ax.axis("off")
        ax.text(0.0, 1.01, text, transform=ax.transAxes, ha="left", va="bottom", fontsize=LABEL)
        bar(
            fig,
            c,
            (5.0 + k * 42.5, 8.5, 30.0, 1.6),
            label,
            ticks,
            "both" if name == "surface_night" else "max",
        )
    N.save(fig, "city_c_maps")


def c_towns():
    """Mean minimum temperature around six cities at 1 km."""
    from pyproj import Transformer

    with np.load(PLACES / "city_maps.npz") as z:
        m = {k: z[k] for k in ("x", "y", "tmin")}
    to = Transformer.from_crs(4326, 27700, always_xy=True)
    fig = F.figure(168.0, 41.0)
    half, w = 30, 26.5
    for k, (name, (la, lo)) in enumerate(TOWNS.items()):
        x, y = (v / 1000 for v in to.transform(lo, la))
        i, j = np.abs(m["y"] - y) <= half, np.abs(m["x"] - x) <= half
        z = m["tmin"][np.ix_(i, j)]
        ax = F.axes_mm(fig, 1.0 + k * 28.0, 10.5, w, w)
        c = ax.pcolormesh(
            m["x"][j] - x,
            m["y"][i] - y,
            np.ma.masked_invalid(z - np.nanpercentile(z, 20)),
            cmap="magma_r",
            vmin=-0.5,
            vmax=2.5,
            rasterized=True,
            shading="nearest",
        )
        ax.set(xlim=(-half, half), ylim=(-half, half), xticks=[], yticks=[], facecolor="#E9EEF3")
        for s in ax.spines.values():
            s.set_linewidth(N.LW["axis"] * 0.8)
            s.set_visible(True)
        ax.text(0.0, 1.02, name, transform=ax.transAxes, ha="left", va="bottom", fontsize=LABEL)
    bar(
        fig,
        c,
        (54.0, 7.1, 60.0, 1.6),
        "Mean minimum temperature against the cooler country around the city (°C)",
        [0, 1, 2],
        "both",
    )
    N.save(fig, "city_c_towns")


def c_hours():
    t = data("city_hours")
    fig = F.figure(55.0, 43.0)
    ax = F.axes_mm(fig, 10.5, 8.5, 43.0, 30.5)
    N.style_axis(ax)
    ax.axhline(0, **N.REFERENCE_LINE)
    for name, c, _text in (
        ("hottest tenth of days", HOT, "hottest 10% of days"),
        ("all days", NIGHT, "all summer days"),
    ):
        s = t[t.days.eq(name)].sort_values("hour")
        x = np.r_[s.hour, 24]
        v = {k: np.r_[s[k], s[k].iloc[0]] for k in ("warmer", "lo", "hi")}
        ax.fill_between(x, v["lo"], v["hi"], color=c, alpha=0.22, lw=0)
        ax.plot(x, v["warmer"], color=c, lw=1.1)
    ax.set(
        xlim=(0, 24),
        xticks=range(0, 25, 6),
        ylim=(-0.4, 2.6),
        yticks=[0, 1, 2],
        xlabel="Hour of the day (UTC)",
        ylabel="City minus country (°C)",
    )
    inside(
        ax,
        [
            (Line2D([], [], color=c, lw=1.1), n)
            for c, n in ((HOT, "hottest 10% of days"), (NIGHT, "all summer days"))
        ],
        loc="upper left",
    )
    title(ax, "Extra heat of dense places")
    N.save(fig, "city_c_hours")


def c_density():
    """Distribution of warm nights over the NHS sites, by population density, in both weather data sets."""
    d = pd.read_parquet(
        HOME / "private/city_heat_sites.parquet", columns=["density_5km", "night", "night_city"]
    )
    q = pd.qcut(d.density_5km, 5, labels=False)
    fig = F.figure(58.0, 43.0)
    ax = F.axes_mm(fig, 10.5, 8.5, 46.0, 30.5)
    N.style_axis(ax)
    for k, (col, c) in enumerate((("night", GREY), ("night_city", NIGHT))):
        for f in range(5):
            v = d[col][q == f].dropna().to_numpy()
            x = f + (k - 0.5) * 0.36
            a, b, m, e, g = np.percentile(v, [5, 25, 50, 75, 95])
            ax.vlines(x, a, g, color=c, lw=0.8)
            ax.vlines(x, b, e, color=c, lw=4.2)
            ax.plot(x, m, "_", color="white", ms=4.6, mew=1.0)
    ax.set(
        xlim=(-0.55, 4.55),
        xticks=range(5),
        ylim=(0, 76),
        yticks=[0, 20, 40, 60],
        xlabel="Population density around the site",
        ylabel="Warm nights in a summer",
    )
    ax.set_xticklabels(["lowest", "", "middle", "", "highest"])
    ax.tick_params(axis="x", length=0)
    inside(
        ax,
        [
            (Line2D([], [], color=c, lw=4.2), n)
            for c, n in ((GREY, "25 km data"), (NIGHT, "with city heat"))
        ],
        loc="upper left",
        handlelength=0.8,
        handletextpad=0.9,
        bbox_to_anchor=(0.03, 1.02),
    )
    title(ax, "Warm nights at NHS sites")
    N.save(fig, "city_c_density")


def c_fifths():
    t = data("city_deprivation")
    t = t[t.fifth.ne("most minus least")].assign(fifth=lambda x: x.fifth.astype(int))
    fig = F.figure(52.0, 43.0)
    ax = F.axes_mm(fig, 10.5, 8.5, 40.0, 30.5)
    N.style_axis(ax)
    ax.axhline(0, **N.REFERENCE_LINE)
    for k, (name, c) in enumerate((("warm", NIGHT), ("hot", HOT))):
        s = t[t.extra.eq(name)].sort_values("fifth")
        x = s.fifth + (k - 0.5) * 0.24
        ax.vlines(x, s.lo, s.hi, color=c, lw=LW, zorder=3)
        mark(ax, x, s.value, (c, "o", True), ms=3.8)
    ax.set(
        xlim=(0.5, 5.5),
        xticks=range(1, 6),
        ylim=(-0.8, 14.5),
        yticks=[0, 5, 10],
        xlabel="Deprivation around the site",
        ylabel="Extra days from city heat",
    )
    ax.set_xticklabels(["least", "", "middle", "", "most"])
    ax.tick_params(axis="x", length=0)
    inside(ax, [dot(NIGHT, "warm nights"), dot(HOT, "hot days")], loc="upper left")
    title(ax, "City heat and deprivation")
    N.save(fig, "city_c_fifths")


def c_risk():
    """Share of sites where high ranks come together: 25 km weather data against local heat."""
    t = data("city_risk")
    t = t[t.people.eq("older or ill")]
    order = [
        ("heat and building", "heat and buildings"),
        ("heat and people", "heat and people"),
        ("all three", "all three"),
    ]
    fig = F.figure(84.0, 42.0)
    for k, (kind, text) in enumerate((("hot days", "Hot days"), ("warm nights", "Warm nights"))):
        ax = F.axes_mm(fig, 27.0 + k * 29.5, 9.0, 26.5, 29.0)
        N.style_axis(ax)
        for q, (src, c) in enumerate((("ERA5", GREY), ("2 km", NIGHT))):
            s = t[t.heat.eq(f"{kind}, {src}")].set_index("overlap").reindex([n for n, _ in order])
            y = np.arange(3) + (q - 0.5) * 0.28
            ax.hlines(y, s.lo, s.hi, color=c, lw=LW, zorder=3)
            mark(ax, s.share, y, (c, "o", True), ms=3.8)
        ax.vlines(s.chance, np.arange(3) - 0.36, np.arange(3) + 0.36, color=BLACK, lw=1.0)
        ax.set(ylim=(2.5, -0.5), yticks=range(3), xlim=(0, 17), xticks=[0, 5, 10, 15])
        ax.set_yticklabels([v for _, v in order] if not k else [])
        ax.tick_params(axis="y", length=0)
        title(ax, text)
        if not k:
            inside(
                ax,
                [
                    dot(GREY, "25 km data"),
                    dot(NIGHT, "with city heat"),
                    (
                        Line2D([], [], color=BLACK, ls="none", marker="|", ms=7, mew=1.0),
                        "by chance",
                    ),
                ],
                loc="lower right",
            )
    fig.text(
        (27.0 + 28.0) / 84.0,
        1.2 / 42.0,
        "Share of the sites (%)",
        ha="center",
        va="bottom",
        fontsize=LABEL,
    )
    N.save(fig, "city_c_risk")


def c_check():
    """Error at weather stations of both data sets."""
    t = data("city_stations")
    fig = F.figure(50.0, 42.0)
    ax = F.axes_mm(fig, 10.5, 9.0, 38.0, 29.0)
    N.style_axis(ax)
    for q, (src, c) in enumerate((("ERA5", GREY), ("2 km model", NIGHT))):
        s = t[t.source.eq(src)].set_index("value").reindex(["max", "min"])
        ax.bar(np.arange(2) + (q - 0.5) * 0.34, s.rmse, 0.3, color=c, lw=0)
    ax.set(
        xlim=(-0.6, 1.6),
        xticks=[0, 1],
        ylim=(0, 2.1),
        yticks=[0, 0.5, 1, 1.5],
        ylabel="Error at 70 stations (°C)",
    )
    ax.set_xticklabels(["daily\nmaximum", "daily\nminimum"], linespacing=0.95)
    ax.tick_params(axis="x", length=0)
    inside(
        ax,
        [
            (Line2D([], [], color=c, lw=4.2), n)
            for c, n in ((GREY, "25 km data"), (NIGHT, "with city heat"))
        ],
        loc="upper right",
        handlelength=0.8,
    )
    title(ax, "Accuracy of both data sets")
    N.save(fig, "city_c_check")


def c_people():
    """People whose nearest acute hospital is hot, old and in bad condition: 25 km weather data against local heat."""
    t = data("city_people")
    order = [
        ("all people", "all people"),
        ("aged 75 or over", "aged 75 or over"),
        ("in bad health", "in bad health"),
        ("most deprived fifth", "most deprived fifth"),
        ("least deprived fifth", "least deprived fifth"),
    ]
    fig = F.figure(84.0, 42.0)
    for k, (kind, text) in enumerate((("hot days", "Hot days"), ("warm nights", "Warm nights"))):
        ax = F.axes_mm(fig, 27.0 + k * 29.5, 9.0, 26.5, 29.0)
        N.style_axis(ax)
        for q, (src, c) in enumerate((("ERA5", GREY), ("2 km", NIGHT))):
            s = (
                t[t.heat.eq(f"{kind}, {src}") & t.risk.eq("both")]
                .set_index("who")
                .reindex([n for n, _ in order])
            )
            y = np.arange(len(order)) + (q - 0.5) * 0.3
            ax.hlines(y, s.lo, s.hi, color=c, lw=LW, zorder=3)
            mark(ax, s.share, y, (c, "o", True), ms=3.6)
        ax.set(
            ylim=(len(order) - 0.45, -0.55),
            yticks=range(len(order)),
            xlim=(0, 36),
            xticks=[0, 10, 20, 30],
        )
        ax.set_yticklabels([v for _, v in order] if not k else [])
        ax.tick_params(axis="y", length=0)
        title(ax, text)
    fig.text(
        (27.0 + 28.0) / 84.0,
        1.2 / 42.0,
        "Share of people (%)",
        ha="center",
        va="bottom",
        fontsize=LABEL,
    )
    N.save(fig, "city_c_people")


def b_where():
    t = data("condition_where").query("measure == 'poor'")
    order = [("kind: acute", "acute"), ("kind: mental health", "mental health"), ("kind: community", "community"), ("kind: non-inpatient", "non-inpatient"), ("PFI", "private finance (PFI)"), ("leased", "leased"),
             ("region: South West", "South West"), ("region: London", "London"), ("region: North East And Yorkshire", "North East and Yorkshire"), ("region: Midlands", "Midlands"), ("region: East Of England", "East of England"), ("region: South East", "South East"), ("region: North West", "North West")]  # fmt: skip
    s = t.set_index("group").reindex([k for k, _ in order])
    fig = F.figure(80.0, 57.0)
    ax = F.axes_mm(fig, 34.0, 9.0, 44.0, 44.0)
    N.style_axis(ax)
    y = np.arange(len(order)) + np.repeat([0, 0.5, 1.0], [4, 2, 7])
    ax.axvline(100 / 3, **N.REFERENCE_LINE)
    ax.hlines(y, s.lo, s.hi, color=BLUE, lw=LW, zorder=3)
    mark(ax, s.share, y, (BLUE, "o", True), ms=3.8)
    ax.set(
        ylim=(y[-1] + 0.6, -0.6),
        yticks=y,
        xlim=(0, 85),
        xticks=[0, 20, 40, 60, 80],
        xlabel="Sites in the worst third (%)",
    )
    ax.set_yticklabels([v for _, v in order])
    ax.tick_params(axis="y", length=0)
    title(ax, "Sites with much severe backlog per m²")
    N.save(fig, "city_b_where")


def b_ratio():
    t = data("condition_consequences").query("measure == 'alike'")
    order = [
        ("unsuitable area", "unsuitable floor area"),
        ("floods", "floods"),
        ("sites with a clinical incident", "sites with a clinical incident"),
        ("sites with overheating", "sites with overheating"),
        ("heat", "heating energy"),
        ("electricity", "electricity"),
        ("spending on backlog", "spending on backlog"),
        ("spending per pound of backlog", "spending per £ of backlog"),
    ]
    fig = F.figure(86.0, 57.0)
    ax = F.axes_mm(fig, 38.0, 9.0, 46.0, 44.0)
    N.style_axis(ax)
    ax.axvline(1, **N.REFERENCE_LINE)
    y = np.arange(len(order))
    for q, (yr, face) in enumerate((("2024_25", "white"), ("2025_26", BLUE))):
        s = t[t.year.eq(yr)].set_index("what").reindex([k for k, _ in order])
        yy = y + (q - 0.5) * 0.3
        ax.hlines(yy, s.lo, s.hi, color=BLUE, lw=LW, zorder=3)
        mark(ax, s.ratio, yy, (BLUE, "o", face != "white"), ms=3.8)
    ax.set_xscale("log")
    ax.set(
        ylim=(len(order) - 0.45, -0.55),
        yticks=y,
        xlim=(0.42, 11),
        xticks=[0.5, 1, 2, 5, 10],
        xlabel="Ratio to other sites of the same kind and size",
    )
    ax.set_xticklabels(["0.5", "1", "2", "5", "10"])
    ax.minorticks_off()
    ax.set_yticklabels([v for _, v in order])
    ax.tick_params(axis="y", length=0)
    inside(
        ax, [dot(BLUE, "2024 to 2025", face="white"), dot(BLUE, "2025 to 2026")], loc="lower right"
    )
    title(ax, "Old sites with much severe backlog")
    N.save(fig, "city_b_ratio")


def b_response():
    t = pd.read_csv(HOME / "building_response.csv")
    t = t[t.sites.str.startswith("all sites")]
    fig = F.figure(80.0, 42.0)
    for k, (what, text) in enumerate((("daily mean", "Daily mean"), ("daily peak", "Daily peak"))):
        ax = F.axes_mm(fig, 27.0 + k * 27.5, 9.0, 24.5, 29.0)
        N.style_axis(ax)
        ax.axvline(0, **N.REFERENCE_LINE)
        for q, (side, c) in enumerate((("heat", HOT), ("cold", COLD))):
            s = (
                t[t.demand.eq(what) & t.side.eq(side)]
                .set_index("trait")
                .reindex(["severe backlog per m2", "older buildings"])
            )
            y = np.arange(2) + (q - 0.5) * 0.28
            ax.hlines(y, s.lo, s.hi, color=c, lw=LW, zorder=3)
            mark(ax, s.gap, y, (c, "o", True), ms=3.8)
        ax.set(ylim=(1.75, -0.5), yticks=[0, 1], xlim=(-4.2, 2.8), xticks=[-4, -2, 0, 2])
        ax.set_yticklabels(
            ["more severe\nbacklog", "older\nbuildings"] if not k else [], linespacing=0.95
        )
        ax.tick_params(axis="y", length=0)
        title(ax, text)
        if not k:
            inside(
                ax,
                [dot(HOT, "heat"), dot(COLD, "cold")],
                loc="center left",
                bbox_to_anchor=(-0.02, 0.556),
            )
    fig.text(
        (27.0 + 26.0) / 80.0,
        1.2 / 42.0,
        "Difference in the rise of demand (% per °C)",
        ha="center",
        va="bottom",
        fontsize=LABEL,
    )
    N.save(fig, "city_b_response")


def t_measures():
    """Share of the variation of daily demand explained by different descriptions of the temperature."""
    t = pd.read_csv(HOME / "temperature_measures.csv").query(
        "demand == 'daily mean' and season != 'all year'"
    )
    order = [
        ("daily minimum", "daily minimum"),
        ("daily maximum", "daily maximum"),
        ("daily mean", "daily mean"),
        ("mean, maximum and minimum", "all three"),
        ("six parts of the day", "six parts of the day"),
        ("daily mean and day before", "daily mean and day before"),
    ]
    groups = [
        ("Acute, without CHP", "acute"),
        ("Other inpatient", "inpatient"),
        ("Other clinical", "clinical"),
    ]
    fig = F.figure(118.0, 47.0)
    for k, (season, text) in enumerate(
        (("June to August", "Summer"), ("November to March", "Winter"))
    ):
        ax = F.axes_mm(fig, 37.0 + k * 41.0, 9.0, 38.0, 34.0)
        N.style_axis(ax)
        ax.axvline(0, **N.REFERENCE_LINE)
        for q, (g, st) in enumerate(groups):
            s = (
                t[t.season.eq(season) & t.group.eq(g)]
                .set_index("temperature")
                .reindex([f"ERA5, {n}" for n, _ in order])
            )
            y = np.arange(len(order)) + (q - 1) * 0.24
            c = (
                {
                    "acute": STYLE["acute"],
                    "inpatient": STYLE["inpatient"],
                    "clinical": STYLE["clinical"],
                }[st]
                if st in STYLE
                else list(STYLE.values())[q]
            )
            ax.hlines(y, s.lo, s.hi, color=c[0], lw=LW, zorder=3)
            mark(ax, s.gain, y, (c[0], c[1], True), ms=3.6)
        ax.set(
            ylim=(len(order) - 0.45, -0.55),
            yticks=range(len(order)),
            xlim=(-13, 8),
            xticks=[-10, -5, 0, 5],
        )
        ax.set_yticklabels([v for _, v in order] if not k else [])
        ax.tick_params(axis="y", length=0)
        title(ax, text)
    fig.text(
        (37.0 + 39.5) / 118.0,
        1.2 / 47.0,
        "Variation explained, against the daily mean (points)",
        ha="center",
        va="bottom",
        fontsize=LABEL,
    )
    N.save(fig, "city_t_measures")


if __name__ == "__main__":
    names = sys.argv[1:] or [k for k in globals() if k[:2] in ("c_", "b_", "t_")]
    for n in names:
        globals()[n]()
        print(n, flush=True)
