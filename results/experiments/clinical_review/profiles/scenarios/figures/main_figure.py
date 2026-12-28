"""Panels of the main figure on extreme weather: scenarios, main results, details.

    .venv/bin/python main_figure.py [name ...]      writes out/main_<name>.pdf at print size
Data: tables of code/scripts/hospital_extremes (main_figure_data.py, rich_results.py, emission_scenarios.py, full_distribution.py,
extrapolation.py, clinical_heating.py). No panel shows a single site.
"""

import sys

import matplotlib.pyplot as plt
from matplotlib.cm import ScalarMappable
from matplotlib.colors import BoundaryNorm, ListedColormap
from matplotlib.patches import PathPatch
from matplotlib.path import Path as MPath

from night import CHANGE, F, G3, HOME, LABEL, LW, MODELS, N, PAPER, STYLE, TICK, Line2D, Patch, dots, legend, mark, np, pd, point, score, table, title
from panels import COLD, HOT, ROOT

BLUE, GREY = N.ROLE["foundation"], "#7A7A7A"
STRONG, WEAK = "other clinical, strong", "other clinical, weak"
HEAT = [("s2022", "", "2022"), ("s2026", "as it was", "2026"), ("s2026", "2040s", "2026 in\n2040s")]
FROST = [("w2010", "as it was", "2010 to\n2011"), ("w2010", "2040s", "in\n2040s")]
SSP, SHADE = ["SSP1-2.6", "SSP2-4.5", "SSP5-8.5"], ["#FFFFFF", "#A6A6A6", "#000000"]
READ = ("#000000", "_", True)
SHOWN = [0.01, 0.1, 0.5, 0.9, 0.99]


def england():
    import geopandas as gpd

    uk = gpd.read_file(ROOT / "code/data/geo/countries_uk.geojson").to_crs(27700).set_index("CTRY24NM").geometry
    return gpd.GeoSeries([uk["England"].simplify(300)], crs=27700)


def edges(lat, lon):
    """Corners of the grid cells in metres on the British National Grid; the grid may run from north to south."""
    import geopandas as gpd

    s = np.sign(lat[1] - lat[0]) * 0.125
    gx, gy = np.meshgrid(np.r_[lon - 0.125, lon[-1] + 0.125], np.r_[lat - s, lat[-1] + s])
    e = gpd.GeoSeries(gpd.points_from_xy(gx.ravel(), gy.ravel()), crs=4326).to_crs(27700)
    return e.x.to_numpy().reshape(gx.shape), e.y.to_numpy().reshape(gx.shape)


def maps():
    """Observed extremes (top) and how often days as extreme as today's most extreme 5% occur in the 2040s (bottom)."""
    with np.load(HOME / "event_maps.npz") as z:
        top = [z["s2026"], z["w2010"]]
        grid = edges(z["lat"], z["lon"])
    with np.load(HOME / "often_maps.npz") as z:
        low, warm = [z["s2026"], z["w2010"]], edges(z["lat"], z["lon"])
    eng = england()
    x0, y0, x1, y1 = eng.total_bounds
    pad = 6000
    shape = MPath.make_compound_path(*[MPath(np.asarray(p.exterior.coords)[:, :2]) for p in getattr(eng.iloc[0], "geoms", [eng.iloc[0]])])
    fig = F.figure(64.0, 81.5)
    w = 24.6
    h = w * (y1 - y0 + 2 * pad) / (x1 - x0 + 2 * pad)
    bars = [
        (np.arange(18, 28.1, 2.0), "YlOrRd", (0.05, 0.85), [18, 22, 26], "both"),
        (np.arange(-8, 2.1, 2.0), "Blues_r", (0.1, 0.9), [-8, -4, 0], "both"),
        (np.array([3, 4, 5, 6, 7, 8, 9, 10.0]), "RdBu_r", None, [3, 5, 7, 9], "neither"),
    ]
    scale = []
    for levels, name, ab, ticks, extend in bars:
        n = len(levels) - 1 + 2 * (extend == "both")
        cmap = ListedColormap(plt.get_cmap(name)(np.linspace(*ab, n) if ab else [0.18, 0.36, 0.58, 0.68, 0.78, 0.88, 0.97]))  # white between 5% and less
        scale.append((BoundaryNorm(levels, n, extend=extend), cmap, ticks, extend))
    for k, (row, (X, Y)) in enumerate(((top, grid), (low, warm))):
        for j in range(2):
            norm, cmap, *_ = scale[j if not k else 2]
            ax = F.axes_mm(fig, 2.0 + j * (w + 7.5), 81.5 - 3.6 - h - k * (h + 12.6), w, h)
            m = ax.pcolormesh(X, Y, row[j], cmap=cmap, norm=norm, rasterized=True)
            clip = PathPatch(shape, transform=ax.transData, fc="none", ec="none")
            ax.add_patch(clip)
            m.set_clip_path(clip)
            eng.boundary.plot(ax=ax, color="#1A1A1A", linewidth=0.35)
            ax.set(xlim=(x0 - pad, x1 + pad), ylim=(y0 - pad, y1 + pad), aspect="equal")
            ax.axis("off")
            text = [["Hottest days, 2026", "Coldest days, 2010 to 2011"], ["Hot days, 2040s", "Cold days, 2040s"]][k][j]
            ax.text(0.0, 1.01, text, transform=ax.transAxes, ha="left", va="bottom", fontsize=LABEL)
    y = 81.5 - 3.6 - h - 2.4
    for j, (x, width, y) in enumerate([(3.5, 21.0, y), (35.6, 21.0, y), (12.5, 37.0, y - h - 12.6)]):
        norm, cmap, ticks, extend = scale[j]
        cb = fig.colorbar(ScalarMappable(norm=norm, cmap=cmap), cax=F.axes_mm(fig, x, y, width, 1.6), orientation="horizontal", ticks=ticks, extend=extend, extendfrac=0.12)
        cb.set_label(["Temperature (°C)", "Temperature (°C)", "Share of days (%), now 5%"][j], fontsize=LABEL, labelpad=1.0)
        cb.outline.set_linewidth(N.LW["axis"] * 0.8)
        cb.ax.minorticks_off()
        cb.ax.tick_params(labelsize=TICK, length=1.5, width=N.LW["tick"], pad=1.0)
    N.save(fig, "main_maps")


def temperatures():
    """Distribution of the daily temperature of all sites; the solid part is the hottest or coldest 5% of days of each site."""
    t = table("event_temperatures")
    names = {"realised": ["2025 (test period)", "2025 to 2026\n(test period)"], "s2022": "2022", "s2026": "2026", "s2026@2040s": "2026 in the 2040s", "w2010": "2010 to 2011", "w2010@2040s": "2010 to 2011\nin the 2040s"}
    fig = F.figure(103.0, 34.0)
    top = t.density.max()
    for k, (season, colour, text, x, w, lim) in enumerate([("summer", HOT, "June to August", 23.0, 29.0, (8, 34)), ("winter", COLD, "December to February", 73.0, 29.0, (-12, 16))]):
        s = t[t.season.eq(season)]
        order = list(dict.fromkeys(s["name"]))
        n = len(order)
        ax = F.axes_mm(fig, x, 7.5, w, 22.8)
        N.style_axis(ax)
        for i, name in enumerate(order):
            q = s[s["name"].eq(name)]
            c = GREY if name == "realised" else colour
            size = 1.75 / top if n == 4 else 1.4 / top
            ax.fill_between(q.temperature, -i, -i + size * q.density, color="#FFFFFF", lw=0, zorder=1.8 + i)
            ax.fill_between(q.temperature, -i, -i + size * q.density, color=c, alpha=0.3, lw=0, zorder=2 + i)
            ax.fill_between(q.temperature, -i, -i + size * q.extreme, color=c, lw=0, zorder=2.2 + i)
            ax.plot(q.temperature, -i + size * q.density, color=c, lw=0.7, zorder=2.4 + i)
        ax.set(xlim=lim, ylim=(-n + 0.92, 1.8 if n == 4 else 1.35), yticks=[-i + 0.12 for i in range(n)], xlabel="Daily mean temperature (°C)")
        ax.set_yticklabels([names[v][k] if v == "realised" else names[v] for v in order], linespacing=1.0)
        ax.tick_params(axis="y", length=0)
        ax.spines["left"].set_visible(False)
        title(ax, text)
    N.save(fig, "main_temperatures")


def week():
    """One forecast for acute hospitals with the temperature forecast of the time and with the weather of summer 2026."""
    t = table("example_week")
    fig = F.figure(103.0, 40.5)
    axes = [F.axes_mm(fig, 13.0, 28.2, 89.0, 8.6), F.axes_mm(fig, 13.0, 7.8, 89.0, 18.6)]
    a, b = (t[t.weather.eq(v)] for v in ("issued", "s2026"))
    axes[0].plot(a.day, a.temperature, color=GREY, lw=LW)
    axes[0].plot(b.day, b.temperature, color=HOT, lw=LW)
    axes[0].set(ylim=(8, 33), yticks=[10, 20, 30])
    axes[0].set_ylabel("Temp.\n(°C)", linespacing=1.05)
    ax = axes[1]
    ax.fill_between(b.day, b.p10, b.p90, color=BLUE, alpha=0.28, lw=0)
    ax.plot(b.day, b.p99, color=BLUE, lw=0.6)
    ax.plot(b.day, b.p50, color=BLUE, lw=1.1)
    ax.plot(a.day, a.p50, color=GREY, lw=LW)
    ax.set(ylim=(0, 380), yticks=[0, 100, 200, 300])
    ax.set_ylabel("Demand\n(% of mean)", linespacing=1.05)
    noon = 1 - t.hour.iloc[0] / 24 - 0.5 / 24
    for ax in axes:
        N.style_axis(ax)
        ax.set(xlim=(0, 7), xticks=noon + np.arange(7))
        ax.set_xticklabels([])
    for i, d in enumerate("Sat Sun Mon Tue Wed Thu Fri".split()):
        axes[1].text(min(noon + i + 0.5, (noon + i + 7) / 2), -16, d, ha="center", va="top", fontsize=TICK)
    axes[1].set_xlabel("Day of the forecast", labelpad=6.3)
    items = [
        (Line2D([], [], color=GREY, lw=LW), "test-period weather"),
        (Line2D([], [], color=HOT, lw=LW), "summer 2026 weather"),
        (Line2D([], [], color=BLUE, lw=1.1), "median"),
        (Patch(color=BLUE, alpha=0.28, lw=0), "10% to 90%"),
        (Line2D([], [], color=BLUE, lw=0.6), "99%"),
    ]
    fig.legend(*zip(*items), loc="upper right", bbox_to_anchor=(1.0, 1.0), ncol=5, frameon=False, borderaxespad=0, borderpad=0, fontsize=TICK, handlelength=1.4, handletextpad=0.4, columnspacing=0.9)
    N.save(fig, "main_week")


def often():
    """How often days as extreme as the most extreme 5% of the present climate occur in the 2030s and 2040s: median and range of 12 climate models."""
    t = table("decade_weather").query("measure == 'days'")
    kinds = [("hottest 5%, summer", "hot"), ("wettest 5%, summer", "wet"), ("brightest 5%, summer", "bright"), ("coldest 5%, winter", "cold"), ("wettest 5%, winter", "wet"), ("darkest 5%, winter", "dark")]
    fig = F.figure(103.0, 40.5)
    for k, d in enumerate(("2030s", "2040s")):
        ax = F.axes_mm(fig, 13.0 + k * 45.5, 11.5, 43.5, 25.2)
        N.style_axis(ax)
        ax.axhline(5, **N.REFERENCE_LINE)
        for i, (name, _) in enumerate(kinds):
            for q, s in enumerate(SSP):
                r = t[t.extreme.eq(name) & t.decade.eq(d) & t.scenario.eq(s)].iloc[0]
                x = i + (q - 1) * 0.24
                ax.vlines(x, r.lowest, r.highest, color="#000000", lw=0.6, zorder=3)
                ax.plot(x, r["median"], ls="none", marker="o", ms=3.4, mfc=SHADE[q], mec="#000000", mew=0.5, zorder=4)
        ax.set(xlim=(-0.5, 5.5), xticks=range(6), ylim=(0, 14), yticks=[0, 5, 10])
        ax.set_xticklabels([v for _, v in kinds])
        for at, season in ((1, "Summer"), (4, "Winter")):
            ax.text(at, -2.1, season, ha="center", va="top", fontsize=LABEL)
        ax.tick_params(axis="x", length=0)
        title(ax, d)
        if k:
            ax.set_yticklabels([])
        else:
            ax.set_ylabel("Share of days (%)")
    items = [(Line2D([], [], ls="none", marker="o", ms=3.6, mfc=c, mec="#000000", mew=0.5), n) for c, n in zip(SHADE, ("low emissions", "intermediate emissions", "very high emissions"))]
    legend(fig, items, ncol=3)
    N.save(fig, "main_often")


def groups():
    """Chronos-3 Large: change on the hottest or coldest days by clinical group, as it was and in the climate of the 2040s."""
    t = table("decade_demand").query("days == 'extreme' and outcome == 'mean' and model == 'large' and scenario in ['', 'SSP2-4.5'] or (scenario != scenario and days == 'extreme' and outcome == 'mean' and model == 'large')")
    first = table("rich_changes").query("lead == 0 and issues == 'own' and days == 'extreme' and outcome == 'mean' and model == 'large' and scenario == 's2022'")
    fig = F.figure(64.0, 42.0)
    x0 = 12.5
    for text, events in (("Hottest days, summer", HEAT), ("Coldest, winter", FROST)):
        w = 9.8 * len(events)
        ax = F.axes_mm(fig, x0, 10.0, w, 28.3)
        N.style_axis(ax)
        ax.axhline(0, **N.REFERENCE_LINE)
        for i, g in enumerate(G3):
            rows = []
            for event, decade, _ in events:
                d = first[first.group.eq(g)] if event == "s2022" else t[t.weather.eq(event) & t.group.eq(g) & t.decade.eq(decade)]
                assert len(d) == 1, (event, decade, g, len(d))
                rows.append(d.iloc[0][["change", "lo", "hi"]].astype(float))
            s = pd.DataFrame(rows)
            colour, marker, filled = STYLE[g]
            x = np.arange(len(events)) + (i - 1) * 0.24
            ax.vlines(x, s.lo, s.hi, color=colour, lw=LW, zorder=3)
            mark(ax, x, s.change, (colour, marker, filled), ms=4.0)
        ax.set(xlim=(-0.5, len(events) - 0.5), xticks=range(len(events)), ylim=(-1.5, 28), yticks=[0, 10, 20])
        ax.set_xticklabels([v for *_, v in events], linespacing=0.95)
        ax.tick_params(axis="x", length=0)
        title(ax, text)
        if x0 > 20:
            ax.set_yticklabels([])
        else:
            ax.set_ylabel(CHANGE, linespacing=1.05)
        x0 += w + 2.0
    N.save(fig, "main_groups")


def models():
    t = table("rich_changes").query("lead == 0 and issues == 'own' and days == 'extreme' and outcome == 'mean' and group == 'All sites' and scenario in ['s2026', 'w2010']")
    fig = F.figure(48.0, 42.0)
    ax = F.axes_mm(fig, 12.5, 10.0, 35.0, 28.3)
    N.style_axis(ax)
    ax.axhline(0, **N.REFERENCE_LINE)
    dots(ax, t, ["s2026", "w2010"], "scenario", list(MODELS), 0.13, 4.0)
    ax.set(xlim=(-0.5, 1.5), xticks=range(2), ylim=(-1.2, 22), yticks=[0, 5, 10, 15, 20])
    ax.set_xticklabels(["Hottest days,\n2026", "Coldest days,\n2010 to 2011"], linespacing=0.95)
    ax.tick_params(axis="x", length=0)
    ax.set_ylabel(CHANGE, linespacing=1.05)
    title(ax, "All sites, six models")
    N.save(fig, "main_models")


def emission():
    """Chronos-3 Large: change at the end of the century in three emission scenarios."""
    t = table("emission_scenarios").query("model == 'large' and outcome == 'mean' and days == 'extreme' and period == '2081-2100'")
    ssp = ["SSP1-2.6", "SSP2-4.5", "SSP5-8.5"]
    fig = F.figure(54.0, 42.0)
    for k, (season, text) in enumerate([("summer", "Hottest days"), ("winter", "Coldest days")]):
        ax = F.axes_mm(fig, 12.5 + k * 21.5, 10.0, 19.5, 28.3)
        N.style_axis(ax)
        ax.axhline(0, **N.REFERENCE_LINE)
        for i, g in enumerate(G3):
            q = t[t.season.eq(season) & t.group.eq(g)].set_index("scenario").reindex(ssp)
            colour, marker, filled = STYLE[g]
            x = np.arange(3) + (i - 1) * 0.24
            ax.vlines(x, q.lo, q.hi, color=colour, lw=LW, zorder=3)
            mark(ax, x, q.change, (colour, marker, filled), ms=3.6)
        ax.set(xlim=(-0.5, 2.5), xticks=range(3), ylim=(-6.5, 18.5), yticks=[-5, 0, 5, 10, 15])
        ax.set_xticklabels(["1–2.6", "2–4.5", "5–8.5"])
        if k:
            ax.set_yticklabels([])
        else:
            ax.set_ylabel(CHANGE, linespacing=1.05)
        title(ax, text)
    fig.text(33.0 / 54.0, 6.0 / 42.0, "Emission scenario (SSP)", ha="center", va="top", fontsize=LABEL)
    N.save(fig, "main_emission")


def light():
    """Only one variable changed: rain or irradiance of an extreme day. Models against readings, all sites."""
    r = table("rain_and_light").query("outcome == 'mean' and group == 'All sites' and terms == 'together'")
    t = table("rich_changes").query("lead == 0 and issues == 'own' and days == 'all' and outcome == 'mean' and group == 'All sites' and scenario in ['wet', 'dark', 'bright'] and fortnights >= 7")  # complete runs only
    keys = [("wet", "winter", "wettest 5%", "Wet,\nwinter"), ("dark", "winter", "darkest 5%", "Dark,\nwinter"), ("bright", "winter", "brightest 5%", "Bright,\nwinter"), ("bright", "summer", "brightest 5%", "Bright,\nsummer")]
    order = [m for m in MODELS if m in set(t.model)]
    print("main_light shows", order)
    fig = F.figure(54.0, 42.0)
    ax = F.axes_mm(fig, 12.5, 10.0, 41.0, 28.3)
    N.style_axis(ax)
    ax.axhline(0, **N.REFERENCE_LINE)
    for i, (run, season, days, _) in enumerate(keys):
        q = r[r.season.eq(season) & r.days.eq(days)].iloc[0]
        ax.vlines(i - 0.36, q.lo, q.hi, color="#000000", lw=LW, zorder=3)
        mark(ax, i - 0.36, q.change, READ, ms=4.0)
        for k, m in enumerate(order):
            z = t[t.model.eq(m) & t.scenario.eq(run) & t.season.eq(season)]
            if len(z):
                _, colour, _, marker, filled = MODELS[m]
                x = i - 0.22 + k * 0.115
                ax.vlines(x, z.lo, z.hi, color=colour, lw=LW, zorder=3)
                mark(ax, x, z.change, (colour, marker, filled), ms=3.2)
    ax.set(xlim=(-0.5, 3.5), xticks=range(4), ylim=(-9, 6), yticks=[-8, -4, 0, 4])
    ax.set_xticklabels([v for *_, v in keys], linespacing=0.95)
    ax.tick_params(axis="x", length=0)
    ax.set_ylabel(CHANGE, linespacing=1.05)
    title(ax, "Only rain or irradiance changed")
    N.save(fig, "main_light")


def hours():
    """Chronos-3 Large: change by half-hour on the hottest and coldest days."""
    t = table("heterogeneity_hours").query("source == 'large'")
    fig = F.figure(62.0, 39.0)
    for k, (season, text) in enumerate((("heat", "Hottest days"), ("cold", "Coldest days"))):
        ax = F.axes_mm(fig, 12.0 + k * 25.5, 8.0, 23.8, 27.3)
        N.style_axis(ax)
        ax.axhline(0, **N.REFERENCE_LINE)
        for g in G3:
            s = t[t.season.eq(season) & t.group.eq(g)].sort_values("hour")
            colour, marker, filled = STYLE[g]
            if s.lo.notna().all():
                ax.fill_between(s.hour, s.lo, s.hi, color=colour, alpha=0.15, lw=0)
            ax.plot(s.hour, s.change, color=colour, lw=LW)
            q = s[s.hour % 6 == 3]
            mark(ax, q.hour, q.change, (colour, marker, filled), ms=3.2)
        ax.set(xlim=(0, 24), xticks=[0, 6, 12, 18], ylim=(-4, 46), yticks=[0, 20, 40], xlabel="Hour of the day")
        title(ax, text)
        if k:
            ax.set_yticklabels([])
        else:
            ax.set_ylabel(CHANGE, linespacing=1.05)
    N.save(fig, "main_hours")


def explained():
    """How much of the differences between sites can be predicted for hospitals of other trusts."""
    t = table("heterogeneity_explained")
    keys = [("group and CHP", "group"), ("+ place", "+ place"), ("+ ERIC", "+ ERIC"), ("+ load shape", "+ load shape"), ("own measured reaction", "own readings")]
    fig = F.figure(46.0, 39.0)
    ax = F.axes_mm(fig, 16.5, 8.0, 28.5, 27.3)
    N.style_axis(ax)
    ax.axvline(0, **N.REFERENCE_LINE)
    for k, (o, colour) in enumerate((("heat, six models", HOT), ("cold, six models", COLD))):
        s = t[t.outcome.eq(o)].set_index("inputs").reindex([n for n, _ in keys])
        y = np.arange(len(keys)) + (k - 0.5) * 0.3
        ax.hlines(y, s.lo, s.hi, color=colour, lw=LW, zorder=3)
        mark(ax, s.explained, y, (colour, "o", True), ms=3.8)
    ax.set(ylim=(4.6, -0.6), yticks=range(5), xlim=(-25, 88), xticks=[0, 40, 80], xlabel="Differences explained (%)")
    ax.set_yticklabels([v for _, v in keys])
    ax.tick_params(axis="y", length=0)
    items = [(Line2D([], [], ls="none", marker="o", ms=4, color=c), n) for c, n in ((HOT, "heat"), (COLD, "cold"))]
    ax.legend(*zip(*items), loc="upper right", frameon=False, borderpad=0, borderaxespad=0.2, fontsize=TICK, handlelength=1.0, handletextpad=0.3, labelspacing=0.25)
    title(ax, "Differences between sites")
    N.save(fig, "main_explained")


TRAITS = [
    ("acute (against all others)", "acute"), ("CHP", "combined heat and power"), ("northern England", "northern England"), ("London", "London"), ("rural", "rural"), ("leased", "leased"), ("heat pumps", "heat pumps"),
    ("floor area", "floor area"), ("building year", "newer building"), ("electricity per m2", "electricity per m²"), ("heating fuel per m2", "heating fuel per m²"),
    ("backlog per m2", "maintenance backlog per m²"), ("water per m2", "water per m²"), ("night demand", "night demand"), ("weekend demand", "weekend demand"),
]  # fmt: skip


def traits():
    """Relation of one trait at a time with the reaction to heat and cold: readings and mean of six models."""
    t = table("heterogeneity")
    fig = F.figure(100.0, 66.0)
    for k, (side, text) in enumerate((("heat", "Heat"), ("cold", "Cold"))):
        ax = F.axes_mm(fig, 33.0 + k * 34.0, 13.0, 32.0, 49.0)
        N.style_axis(ax)
        ax.axvline(0, **N.REFERENCE_LINE)
        ax.axhline(6.5, color="#BBBBBB", lw=0.5, zorder=0)
        for q, (source, colour, marker) in enumerate((("readings", "#000000", "o"), ("six models", BLUE, "D"))):
            d = t[t.outcome.eq(f"{side}, {source}")].set_index("trait").reindex([n for n, _ in TRAITS])
            y = np.arange(len(TRAITS)) + (q - 0.5) * 0.34
            ax.hlines(y, d.lo, d.hi, color=colour, lw=LW, zorder=3)
            for yy, (_, r) in zip(y, d.iterrows()):
                mark(ax, r.effect, yy, (colour, marker, bool(r.q < 0.1)), ms=3.4)
        ax.set(ylim=(len(TRAITS) - 0.4, -0.6), yticks=range(len(TRAITS)), xlim=(-2, 2.2), xticks=[-2, -1, 0, 1, 2], xlabel="Difference in reaction (s.d.)")
        ax.set_yticklabels([v for _, v in TRAITS] if not k else [])
        ax.tick_params(axis="y", length=0)
        title(ax, text)
    items = [(Line2D([], [], ls="none", marker=m, ms=4, color=c, mfc=f), n) for m, c, f, n in (("o", "#000000", "#000000", "meter readings"), ("D", BLUE, BLUE, "mean of six models"), ("o", "#000000", "white", "not clear after correction"))]
    legend(fig, items, ncol=3)
    N.save(fig, "main_traits")


def unseen():
    """Hospitals that a model has not seen: error by lead day (temperature as input) and change in extreme weather (all five weather variables)."""
    t = table("unseen_models").query("measure == 'crps' and days == 'all' and group == 'All sites' and lead > 0")
    r = table("unseen_rich").query("what != 'crps' and lead == 0 and group != 'All sites'")
    fig = F.figure(62.0, 66.0)
    ax = F.axes_mm(fig, 13.0, 43.5, 48.0, 18.5)
    N.style_axis(ax)
    lines = [("lightgbm", "LightGBM, all hospitals", "-"), ("lightgbm", "LightGBM, trust left out", "--"), ("timexer", "TimeXer, all hospitals", "-"), ("timexer", "TimeXer, trust left out", "--"), ("large", "Chronos-3 Large", "--")]
    for m, name, style in lines:
        _, colour, _, marker, filled = MODELS[m]
        d = t[t.model.eq(name)].sort_values("lead")
        ax.plot(d.lead, d.value, color=colour, lw=LW, ls=style, zorder=3)
        if style == "-" or m == "large":
            mark(ax, d.lead, d.value, (colour, marker, filled), ms=3.6)
    ax.set(xlim=(0.7, 7.3), xticks=range(1, 8), ylim=(6, 14), yticks=[6, 8, 10, 12, 14], xlabel="Lead time (days)")
    ax.set_ylabel("CRPS\n(% of mean demand)", linespacing=1.05)
    title(ax, "Forecast error")
    ax = F.axes_mm(fig, 13.0, 8.5, 22.5, 22.5)
    N.style_axis(ax)
    ax.plot([0, 20], [0, 20], **N.REFERENCE_LINE)
    for m, name in (("lightgbm", "LightGBM"), ("timexer", "TimeXer")):
        d = r[r.model.eq(name)].pivot(index=["what", "group"], columns="version", values="value")
        _, colour, _, marker, filled = MODELS[m]
        mark(ax, d["all hospitals"], d["trust left out"], (colour, marker, filled), ms=3.6)
    ax.set(xlim=(0, 20), ylim=(0, 20), xticks=[0, 10, 20], yticks=[0, 10, 20], xlabel="All hospitals (%)", ylabel="Trust left out (%)")
    title(ax, "Change in demand")
    items = [(Line2D([], [], color=MODELS[m][1], lw=LW, marker=MODELS[m][3], ms=4, mfc=MODELS[m][1] if MODELS[m][4] else "white"), n) for m, n in (("lightgbm", "LightGBM"), ("timexer", "TimeXer"), ("large", "Chronos-3 Large"))]
    items += [(Line2D([], [], color="#000000", lw=LW, ls=q), n) for q, n in (("-", "all hospitals"), ("--", "not seen"))]
    fig.legend(*zip(*items), loc="upper left", bbox_to_anchor=(38.0 / 62.0, 30.5 / 66.0), frameon=False, borderpad=0, borderaxespad=0, fontsize=TICK, handlelength=2.0, handletextpad=0.5, labelspacing=0.45)
    N.save(fig, "main_unseen")


def decades():
    """Typical year of the 2030s and 2040s against the present climate, Chronos-3 Large, three emission scenarios."""
    t = table("decade_demand").query("weather == 'present' and outcome == 'mean' and model == 'large'")
    keys = [("summer", "extreme", "Hottest days"), ("winter", "extreme", "Coldest days"), ("year", "all", "Full year")]
    fig = F.figure(100.0, 44.0)
    for k, (season, days, text) in enumerate(keys):
        ax = F.axes_mm(fig, 12.5 + k * 29.5, 13.0, 27.5, 27.0)
        N.style_axis(ax)
        ax.axhline(0, **N.REFERENCE_LINE)
        for i, g in enumerate(G3):
            d = t[t.season.eq(season) & t.days.eq(days) & t.group.eq(g)]
            colour, marker, _ = STYLE[g]
            for j, decade in enumerate(("2030s", "2040s")):
                v = d[d.decade.eq(decade)].set_index("scenario").change.reindex(SSP)
                x = j + (i - 1) * 0.26
                ax.vlines(x, v.min(), v.max(), color=colour, lw=LW, zorder=3)
                mark(ax, x, v["SSP2-4.5"], (colour, marker, True), ms=3.8)
        ax.set(xlim=(-0.5, 1.5), xticks=range(2), ylim=(-2, 3.4), yticks=[-2, -1, 0, 1, 2, 3])
        ax.set_xticklabels(["2030s", "2040s"])
        ax.tick_params(axis="x", length=0)
        title(ax, text)
        if k:
            ax.set_yticklabels([])
        else:
            ax.set_ylabel(CHANGE, linespacing=1.05)
    items = [(Line2D([], [], ls="none", marker=STYLE[g][1], ms=4, color=STYLE[g][0]), n) for g, n in zip(G3, ("acute", "other inpatient", "other clinical"))]
    legend(fig, items, ncol=3)
    N.save(fig, "main_decades")


def quantiles():
    """Chronos-3 Base: change of every quantile of the daily peak."""
    t = table("distribution_shift").query("outcome == 'peak' and days == 'extreme' and level >= 0.01 and level <= 0.991 and model == 'base'")
    fig = F.figure(59.0, 39.0)
    for k, (event, text) in enumerate([("s2026", "Hottest days"), ("w2010", "Coldest days")]):
        ax = F.axes_mm(fig, 12.0 + k * 24.0, 8.0, 22.0, 27.3)
        N.style_axis(ax)
        ax.axhline(0, **N.REFERENCE_LINE)
        for g in G3:
            s = t[t.scenario.eq(event) & t.group.eq(g)].sort_values("level")
            colour, marker, filled = STYLE[g]
            if s.lo.notna().all():
                ax.fill_between(score(s.level), s.lo, s.hi, color=colour, alpha=0.15, lw=0)
            ax.plot(score(s.level), s.change, color=colour, lw=LW, zorder=3)
            q = s[s.level.round(4).isin(PAPER)]
            mark(ax, score(q.level), q.change, (colour, marker, filled), ms=3.4)
        ax.set(xlim=score([0.008, 0.9925]), xticks=score(SHOWN), ylim=(-4, 104), yticks=[0, 25, 50, 75, 100], xlabel="Quantile (%)")
        ax.set_xticklabels([f"{100 * p:g}" for p in SHOWN])
        title(ax, text)
        if k:
            ax.set_yticklabels([])
        else:
            ax.set_ylabel("Change in daily peak\n(% of mean demand)", linespacing=1.05)
    N.save(fig, "main_quantiles")


def beyond():
    """Heat: the relation inside and beyond the temperatures of the training data, readings and three models."""
    t = table("extrapolation").query("outcome == 'median' and beyond == beyond and side == 'heat' and change == change")
    fig = F.figure(46.0, 39.0)
    ax = F.axes_mm(fig, 13.5, 8.0, 31.5, 27.3)
    N.style_axis(ax)
    ax.axvspan(0, 8.8, color="#EEEEEE", lw=0, zorder=0)
    ax.axhline(0, **N.REFERENCE_LINE)
    r = t[t.source.eq("readings, all years")].sort_values("beyond")
    ax.fill_between(r.beyond, r.lo, r.hi, color="#000000", alpha=0.12, lw=0)
    ax.plot(r.beyond, r.change, color="#000000", lw=1.2, zorder=4)
    for i, m in enumerate(["regression", "lightgbm", "large"]):
        _, colour, _, marker, filled = MODELS[m]
        q = t[t.source.eq(m) & (t.beyond <= 8)].sort_values("beyond")
        x = q.beyond + (i - 1) * 0.3
        ax.vlines(x, q.lo, q.hi, color=colour, lw=0.6)
        ax.plot(x, q.change, color=colour, lw=LW, zorder=3)
        mark(ax, x, q.change, (colour, marker, filled), ms=3.2)
    ax.set(xlim=(-12.8, 8.8), xticks=range(-12, 9, 4), ylim=(-15.5, 11), yticks=[-15, -10, -5, 0, 5, 10], xlabel="°C above the training data")
    ax.set_ylabel(CHANGE, linespacing=1.05)
    title(ax, "Heat, June to August")
    N.save(fig, "main_beyond")


def heating():
    """Readings: increase for each degree colder by time of day, other clinical sites with a strong or weak reaction."""
    d = table("clinical_heating_day")
    fig = F.figure(44.0, 39.0)
    ax = F.axes_mm(fig, 12.0, 8.0, 30.0, 27.3)
    N.style_axis(ax)
    ax.axhline(0, **N.REFERENCE_LINE)
    for k, filled in ((STRONG, True), (WEAK, False)):
        s = d[d.kind.eq(k)].sort_values("hour")
        ax.fill_between(s.hour, s.lo, s.hi, color="#000000", alpha=0.12, lw=0)
        ax.plot(s.hour, s.rise, color="#000000", lw=LW)
        q = s[s.hour % 3 == 0]
        mark(ax, q.hour, q.rise, ("#000000", "^", filled), ms=3.4)
    ax.set(xlim=(-0.5, 24), xticks=range(0, 25, 6), ylim=(-0.5, 16.5), yticks=[0, 5, 10, 15], xlabel="Hour of the day")
    ax.set_ylabel("Increase for each °C\ncolder (% of mean demand)", linespacing=1.05)
    items = [(Line2D([], [], color="#000000", lw=LW, marker="^", ms=3.8, mfc=c), n) for c, n in (("#000000", "strong reaction"), ("white", "weak reaction"))]
    ax.legend(*zip(*items), loc="upper right", frameon=False, borderpad=0, borderaxespad=0, fontsize=TICK, handlelength=1.8, handletextpad=0.4, labelspacing=0.25)
    title(ax, "Other clinical, readings")
    N.save(fig, "main_heating")


def key():
    fig = F.figure(168.0, 6.6)
    kw = dict(loc="center", frameon=False, borderpad=0, borderaxespad=0, fontsize=TICK, handletextpad=0.4, columnspacing=1.6, handlelength=1.4)
    first = [(Line2D([], [], ls="none", marker=STYLE[g][1], ms=4, color=STYLE[g][0]), n) for g, n in zip(G3, ("acute", "other inpatient", "other clinical"))]
    first += [(Line2D([], [], ls="none", marker="_", ms=7, mew=1.3, color="#000000"), "meter readings")]
    fig.legend(*zip(*first), bbox_to_anchor=(0.5, 0.77), ncol=5, **kw)
    fig.legend(*zip(*[point(m) for m in MODELS]), bbox_to_anchor=(0.5, 0.25), ncol=6, **kw)
    N.save(fig, "main_key")


PANELS = dict(unseen=unseen, traits=traits, decades=decades, often=often, light=light, hours=hours, explained=explained, maps=maps, temperatures=temperatures, week=week, groups=groups, models=models, emission=emission, quantiles=quantiles, beyond=beyond, heating=heating, key=key)

if __name__ == "__main__":
    for name in sys.argv[1:] or PANELS:
        PANELS[name]()
