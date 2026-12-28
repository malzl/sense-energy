"""Panels of the two scenario figures and the supplementary panels, in the style of the article.

    .venv/bin/python panels.py            reads the tables of code/scripts/hospital_extremes in the folder above

Response figure:  response_steps, response_days, response_heat, response_cold, response_exchange, response_record
Scenario figure:  scenario_maps, scenario_weather, scenario_spells, scenario_climate, scenario_sites
Extra:            extra_heatpumps, extra_irradiance
A model without finished runs is left out and named on the terminal.
"""

import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[5]
sys.dont_write_bytecode = True
sys.path[:0] = [
    str(HERE.parents[1] / "figure_agent/current/fig5_weather"),
    str(HERE.parents[1] / "figure_agent/current/fig3_benchmark"),
    str(ROOT / "code/scripts/hospital_extremes"),
]

import fig5_weather as F  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

N, np, pd = F.N, F.np, F.pd
HOME, OUT = HERE.parent, HERE / "out"
N.OUT = OUT
LW, TICK, LABEL = N.LW["secondary"], N.FONT["tick"], N.FONT["label"]
COLD, HOT = N.TEMPERATURE["cold"], N.TEMPERATURE["hot"]
R = N.ROLE
MODELS = {  # name, colour, line, marker, filled
    "relation": ("Meter readings", "#000000", "-", "_", True),
    "regression": ("Linear regression", R["statistical"], (0, (4, 1.2, 1, 1.2)), "X", True),
    "lightgbm": ("LightGBM", R["trained"], (0, (3.2, 1.6)), "D", False),
    "timexer": ("TimeXer", R["trained"], "-", "D", True),
    "chronos2": ("Chronos-2", R["foundation"], (0, (3, 1.5)), "v", False),
    "base": ("Chronos-3 Base", R["foundation"], (0, (1, 1.2)), "D", False),
    "large": ("Chronos-3 Large", R["foundation"], "-", "D", True),
}
FOUR = ["Acute, without CHP", "Acute, with CHP", "Other inpatient", "Other clinical"]
GROUP = {  # colour, marker, filled, axis label
    FOUR[0]: (N.GROUP3["acute"], "o", True, "Acute,\nno CHP"),
    FOUR[1]: (N.GROUP3["acute"], "o", False, "Acute,\nCHP"),
    FOUR[2]: (N.GROUP3["other inpatient"], "s", True, "Other\ninpatient"),
    FOUR[3]: (N.GROUP3["other clinical"], "^", True, "Other\nclinical"),
}
PCT = "% of mean demand"


def table(name):
    return pd.read_csv(HOME / f"{name}.csv")


def mark(ax, x, y, style, ms=3.6, **kw):
    colour, marker, filled = style
    scale = {"D": 0.89, "s": 0.89, "^": 1.2, "v": 1.2, "X": 1.15, "_": 2.0}.get(marker, 1)
    bar = marker == "_"
    ax.plot(x, y, ls="none", marker=marker, ms=ms * scale, mfc=colour if filled else "#FFFFFF", mec="#FFFFFF" if filled and marker == "X" else colour, mew=1.3 if bar else 0.3 if filled and marker == "X" else 0 if filled else 0.75, zorder=5, **kw)  # fmt: skip


def handle(name):
    label, colour, ls, marker, filled = MODELS[name]
    return Line2D([], [], color=colour, ls=ls if marker != "_" else "none", lw=LW, marker=marker, ms=3.6 * (2.0 if marker == "_" else 0.95), mfc=colour if filled else "#FFFFFF", mec=colour, mew=1.3 if marker == "_" else 0.7), label  # fmt: skip


def legend(fig, items, y=0.0, ncol=4, **kw):
    h, t = zip(*items)
    fig.legend(h, t, loc="lower center", bbox_to_anchor=(0.5, y), ncol=ncol, frameon=False, borderpad=0, fontsize=TICK, handlelength=2.2, handletextpad=0.4, columnspacing=1.2, labelspacing=0.25, **kw)  # fmt: skip


def lead_axis(ax, label=True):
    N.style_axis(ax)
    ax.set(xlim=(0.6, 7.4), xticks=range(1, 8))
    if label:
        ax.set_xlabel("Lead time (days)", labelpad=1.5)


def lines(ax, t, value, lo=None, hi=None, order=None, step=0.09):
    """One line per model over lead days with its 95% interval."""
    have = [m for m in order if m in set(t.model)]
    for i, m in enumerate(have):
        g = t[t.model.eq(m) & t.lead.gt(0)].sort_values("lead")
        _, colour, ls, marker, filled = MODELS[m]
        x = g.lead + (i - (len(have) - 1) / 2) * step
        if lo:
            ax.vlines(x, g[lo], g[hi], color=colour, lw=0.6, zorder=2)
        ax.plot(x, g[value], color=colour, ls=ls, lw=LW, zorder=3)
        mark(ax, x, g[value], (colour, marker, filled), ms=3.3)
    return have


def response_steps():
    t = table("measured_steps")
    edges = ["below 12", "12-16", "16-18", "18-20", "20-22", "above 22"]
    fig = F.figure(168.0, 54.0)
    use = [FOUR[0], FOUR[2], FOUR[3]]
    for k, (outcome, title, low, top) in enumerate([("mean", "Daily mean", -6, 7), ("peak", "Daily peak", -12, 14)]):
        ax = F.axes_mm(fig, 13.0 + k * 80.0, 13.5, 73.5, 35.5)
        N.style_axis(ax)
        ax.axhline(0, **N.REFERENCE_LINE)
        for i, g in enumerate(use):
            s = t[t.group.eq(g) & t.outcome.eq(outcome)].set_index("range").loc[edges]
            x = np.arange(6) + (i - 1) * 0.2
            colour, marker, filled, _ = GROUP[g]
            ax.vlines(x, s.lo, s.hi, color=colour, lw=LW, zorder=3)
            mark(ax, x, s.slope, (colour, marker, filled), ms=4.2)
            if s.lo.min() < low or s.hi.max() > top:
                print("outside the axis:", outcome, g, s.lo.min(), s.hi.max())
        ax.set(xlim=(-0.5, 5.5), xticks=range(6), ylim=(low, top))
        ax.set_xticklabels(["below 12", "12–16", "16–18", "18–20", "20–22", "above 22"])
        ax.text(0, 1.02, title, transform=ax.transAxes, fontsize=LABEL, va="bottom")
        ax.set_xlabel("Realised daily mean temperature (°C)", labelpad=1.5)
        if not k:
            ax.set_ylabel("Change in demand per °C\n(% of mean demand)", linespacing=1.05)
    items = []
    for g, name in zip(use, ["acute without CHP", "other inpatient", "other clinical"]):
        colour, marker, filled, _ = GROUP[g]
        items.append((Line2D([], [], ls="none", marker=marker, ms=4, mfc=colour, mec=colour), name))
    legend(fig, items, ncol=3)
    N.save(fig, "response_steps", data=t)


def response_days():
    """Bias of Chronos-3 Large on the coldest and hottest days: with the calendar alone and with the forecast."""
    t = table("extreme_days")
    t = t[t.model.eq("Chronos-3 Large") & t.lead.gt(0) & t.inputs.isin(["calendar", "temperature"])]
    fig = F.figure(81.0, 52.0)
    for k, (event, colour, title) in enumerate([("cold", COLD, "Coldest days"), ("hot", HOT, "Hottest days")]):
        ax = F.axes_mm(fig, 13.0 + k * 34.5, 13.5, 31.5, 32.5)
        lead_axis(ax)
        ax.axhline(0, **N.REFERENCE_LINE)
        for inputs, ls, filled in [("calendar", (0, (3, 1.5)), False), ("temperature", "-", True)]:
            g = t[t.event.eq(event) & t.extreme & t.inputs.eq(inputs)].sort_values("lead")
            x = g.lead + (0.08 if filled else -0.08)
            ax.vlines(x, g.bias_lo, g.bias_hi, color=colour, lw=0.6, zorder=2)
            ax.plot(x, g.bias, color=colour, ls=ls, lw=LW, zorder=3)
            mark(ax, x, g.bias, (colour, "D", filled), ms=3.5)
        g = t[t.event.eq(event) & ~t.extreme & t.inputs.eq("temperature")].sort_values("lead")
        ax.plot(g.lead, g.bias, color="#7A7A7A", lw=LW, zorder=3)
        ax.set(ylim=(-22, 4), yticks=[-20, -15, -10, -5, 0])
        ax.text(0, 1.03, title, transform=ax.transAxes, fontsize=LABEL, va="bottom")
        if k:
            ax.set_yticklabels([])
        else:
            ax.set_ylabel("Forecast minus demand\n(% of mean demand)", linespacing=1.05)
    items = [(Line2D([], [], color="#000000", ls=(0, (3, 1.5)), lw=LW, marker="D", ms=3.2, mfc="#FFFFFF", mec="#000000", mew=0.7), "without temperature forecast"), (Line2D([], [], color="#000000", lw=LW, marker="D", ms=3.2), "with"), (Line2D([], [], color="#7A7A7A", lw=LW), "other days, with")]
    legend(fig, items, ncol=3)
    N.save(fig, "response_days", data=t)


def response_ratio():
    t = table("slopes").query("outcome == 'mean' and group == -1").rename(columns={"series": "model"})
    order = ["regression", "lightgbm", "timexer", "chronos2", "base", "large"]
    for side in ("heat", "cold"):
        fig = F.figure(54.0, 48.0)
        ax = F.axes_mm(fig, 13.0, 9.0, 39.5, 37.0)
        lead_axis(ax)
        ax.axhline(100, **N.REFERENCE_LINE)
        s = t[t.side.eq(side) & t.model.ne("measured")].copy()
        s["ratio"] *= 100
        lines(ax, s, "ratio", order=order, step=0)
        ax.set(ylim=(0, 118), yticks=[0, 25, 50, 75, 100])
        ax.set_ylabel(f"Reaction to {side}\n(% of the measured reaction)", linespacing=1.05)
        N.save(fig, f"response_{side}", data=s)
    fig = F.figure(168.0, 5.0)
    legend(fig, [handle(m) for m in order], y=0.1, ncol=6)
    N.save(fig, "response_key")


def response_exchange():
    t = table("exchange").query("outcome == 'mean' and lead == 0")
    order = [m for m in ["regression", "lightgbm", "timexer", "chronos2", "base", "large"] if m in set(t.model)]
    fig = F.figure(54.0, 48.0)
    ax = F.axes_mm(fig, 13.0, 9.0, 39.5, 37.0)
    N.style_axis(ax)
    ax.axhline(1, **N.REFERENCE_LINE)
    ax.axhline(0, color="#000000", lw=0.5)
    for k, season in enumerate(("winter", "summer")):
        for i, m in enumerate(order):
            g = t[t.model.eq(m) & t.season.eq(season)].iloc[0]
            _, colour, _, marker, filled = MODELS[m]
            x = k + (i - (len(order) - 1) / 2) * 0.14
            ax.vlines(x, g.lo, g.hi, color=colour, lw=LW, zorder=3)
            mark(ax, x, g.slope, (colour, marker, filled), ms=3.8)
    ax.set(xlim=(-0.5, 1.5), xticks=[0, 1], ylim=(-1.3, 2.5), yticks=[-1, 0, 1, 2], ylabel="Size of the reaction\n(1 = correct)")
    ax.set_xticklabels(["November\nto March", "June to\nAugust"], linespacing=1.0)
    N.save(fig, "response_exchange", data=t)


def response_record():
    t = table("record_heat").query("outcome == 'mean' and days == 'record' and weather == 'issued' and group == 'Without acute CHP'")
    fig = F.figure(81.0, 52.0)
    ax = F.axes_mm(fig, 13.0, 13.5, 66.5, 36.0)
    lead_axis(ax)
    ax.axhline(0, **N.REFERENCE_LINE)
    lines(ax, t, "shortfall", "lo", "hi", order=["regression", "lightgbm", "timexer", "chronos2", "base", "large"], step=0.125)
    ax.set(ylim=(-3, 22), yticks=[0, 5, 10, 15, 20])
    ax.set_ylabel("Demand minus forecast\n(% of mean demand)", linespacing=1.05)
    N.save(fig, "response_record", data=t)


def scenario_maps():
    import geopandas as gpd
    from matplotlib.cm import ScalarMappable
    from matplotlib.colors import BoundaryNorm, ListedColormap

    with np.load(HOME / "warming_maps.npz") as z:
        d, lat, lon = z["change"], z["lat"], z["lon"]
    geo = ROOT / "code/data/geo"
    uk = gpd.read_file(geo / "countries_uk.geojson").to_crs(27700).set_index("CTRY24NM").geometry
    england = gpd.GeoSeries([uk["England"].simplify(300)], crs=27700)
    gx, gy = np.meshgrid(np.r_[lon - 0.125, lon[-1] + 0.125], np.r_[lat - 0.125, lat[-1] + 0.125])
    e = gpd.GeoSeries(gpd.points_from_xy(gx.ravel(), gy.ravel()), crs=4326).to_crs(27700)
    X, Y = e.x.to_numpy().reshape(len(lat) + 1, -1), e.y.to_numpy().reshape(len(lat) + 1, -1)
    levels = np.arange(0, 4.01, 0.5)
    import matplotlib.pyplot as plt

    cmap = ListedColormap(plt.get_cmap("YlOrRd")(np.linspace(0.02, 0.97, len(levels) - 1)))
    norm = BoundaryNorm(levels, cmap.N)
    x0, y0, x1, y1 = england.total_bounds
    pad = 8000
    fig = F.figure(95.0, 76.0)
    w = 27.0
    h = w * (y1 - y0 + 2 * pad) / (x1 - x0 + 2 * pad)
    from matplotlib.path import Path as MPath
    from matplotlib.patches import PathPatch

    rings = []
    for poly in getattr(england.iloc[0], "geoms", [england.iloc[0]]):
        rings.append(MPath(np.asarray(poly.exterior.coords)[:, :2]))
    shape = MPath.make_compound_path(*rings)
    for k in range(2):
        for j in range(3):
            ax = F.axes_mm(fig, 9.0 + j * (w + 1.5), 9.5 + (1 - k) * (h + 1.5), w, h)
            m = ax.pcolormesh(X, Y, d[k, j + 1], cmap=cmap, norm=norm, rasterized=True)
            clip = PathPatch(shape, transform=ax.transData, fc="none", ec="none")
            ax.add_patch(clip)
            m.set_clip_path(clip)
            england.boundary.plot(ax=ax, color="#1A1A1A", linewidth=0.35)
            ax.set(xlim=(x0 - pad, x1 + pad), ylim=(y0 - pad, y1 + pad), aspect="equal")
            ax.axis("off")
            if k == 0:
                ax.text(0.5, 1.0, f"{j + 2} °C", transform=ax.transAxes, ha="center", va="bottom", fontsize=LABEL)
            if j == 0:
                ax.text(-0.12, 0.5, ["Hottest summer days", "Coldest winter nights"][k], transform=ax.transAxes, rotation=90, ha="center", va="center", fontsize=LABEL)
    cax = F.axes_mm(fig, 22.0, 6.2, 57.0, 1.8)
    cb = fig.colorbar(ScalarMappable(norm=norm, cmap=cmap), cax=cax, orientation="horizontal", ticks=[0, 1, 2, 3, 4])
    cb.set_label("Change against the present climate (°C)", fontsize=LABEL, labelpad=1.5)
    cb.outline.set_linewidth(N.LW["axis"] * 0.8)
    cb.ax.tick_params(labelsize=TICK, length=1.5, width=N.LW["tick"], pad=1.0)
    N.save(fig, "scenario_maps")


def scenario_weather():
    """Daily mean temperature of all sites and days: the test year, past extremes, the same in a warmer climate."""
    f = HOME / "weather_distributions.csv"
    if not f.exists():
        from response import windows
        from scenario_base import panel
        from weather_inputs import variant

        a = panel()
        mon = a["month"][a["anchors"]]
        rows = []
        sets = [("summer", (6, 7, 8), ["realised", "s2022", "s2026", "s2026g2", "s2026g4"]), ("winter", (12, 1, 2), ["realised", "w2010", "w2010g2", "w2010g4"])]
        for season, months, names in sets:
            for name in names:
                x = windows(a, variant(name, a)[0])[np.isin(mon, months)][:, :, 0].ravel()
                rows.append((season, name, *np.nanpercentile(x, [0, 5, 25, 50, 75, 95, 100])))
        pd.DataFrame(rows, columns="season name min p5 p25 p50 p75 p95 max".split()).to_csv(f, index=False)
    t = pd.read_csv(f)
    names = {"realised": "2025 (test period)", "s2022": "2022", "s2026": "2026", "s2026g2": "2026, 2 °C climate", "s2026g4": "2026, 4 °C climate", "w2010": "2010 to 2011", "w2010g2": "2010 to 2011, 2 °C climate", "w2010g4": "2010 to 2011, 4 °C climate"}
    fig = F.figure(72.0, 76.0)
    for k, (season, colour, n) in enumerate([("summer", HOT, 5), ("winter", COLD, 4)]):
        g = t[t.season.eq(season)].reset_index(drop=True)
        hh = 5.9 * n
        ax = F.axes_mm(fig, 34.0, 76 - 5.0 - hh if k == 0 else 9.5, 36.0, hh)
        N.style_axis(ax)
        for i, r in g.iterrows():
            c = "#7A7A7A" if r["name"] == "realised" else colour
            ax.hlines(i, r["min"], r["max"], color=c, lw=0.6, zorder=2)
            ax.barh(i, r.p95 - r.p5, left=r.p5, height=0.46, color=c, alpha=0.35, lw=0, zorder=3)
            ax.barh(i, r.p75 - r.p25, left=r.p25, height=0.46, color=c, lw=0, zorder=4)
            ax.vlines(r.p50, i - 0.23, i + 0.23, color="#FFFFFF", lw=1.0, zorder=5)
        ax.set(ylim=(n - 0.4, -0.6), yticks=range(n))
        ax.set_yticklabels(["2025 to 2026 (test period)" if (s == "realised" and k) else names[s] for s in g["name"]])
        ax.tick_params(axis="y", length=0)
        ax.set(xlim=(8, 36) if k == 0 else (-11, 15), xticks=[10, 20, 30] if k == 0 else [-10, 0, 10])
        ax.text(0, 1.01, ["June to August", "December to February"][k], transform=ax.transAxes, fontsize=LABEL, va="bottom")
        if k:
            ax.set_xlabel("Daily mean temperature (°C)", labelpad=1.5)
    N.save(fig, "scenario_weather", data=t)


def spells(outcome="mean", name="scenario_spells"):
    t = table("scenario_changes").query(f"outcome == '{outcome}' and lead == 0 and issues == 'all' and days == 'extreme'")
    order = [m for m in MODELS if m in set(t.model)]
    fig = F.figure(168.0, 60.0)
    span = {"mean": ((-5, 62), (-24, 42)), "peak": ((-5, 125), (-45, 75))}[outcome]
    for k, (event, title) in enumerate([("s2026", "Hottest days of summer 2026"), ("w2010", "Coldest days of the winter of 2010 to 2011")]):
        ax = F.axes_mm(fig, 13.0 + k * 80.0, 17.5, 73.5, 37.5)
        N.style_axis(ax)
        ax.axhline(0, **N.REFERENCE_LINE)
        for i, g in enumerate(FOUR):
            s = t[t.scenario.eq(event) & t.group.eq(g)].set_index("model")
            for q, m in enumerate(order):
                if m not in s.index:
                    continue
                r = s.loc[m]
                _, colour, _, marker, filled = MODELS[m]
                x = i + (q - (len(order) - 1) / 2) * 0.115
                ax.vlines(x, r.lo, r.hi, color=colour, lw=LW, zorder=3)
                mark(ax, x, r.change, (colour, marker if m != "relation" else "o", filled), ms=3.8)
        ax.set(xlim=(-0.5, 3.5), xticks=range(4), ylim=span[k])
        ax.set_xticklabels([GROUP[g][3] for g in FOUR], linespacing=1.0)
        ax.tick_params(axis="x", length=0)
        ax.text(0, 1.02, title, transform=ax.transAxes, fontsize=LABEL, va="bottom")
        if not k:
            ax.set_ylabel("Change in demand\n(% of mean demand)", linespacing=1.05)
    items = [handle(m) for m in order]
    items[0] = (Line2D([], [], ls="none", marker="o", ms=3.8, color="#000000"), "expected from meter readings")
    legend(fig, items, ncol=4)
    N.save(fig, name, data=t)


def climate():
    t = table("climate_spread").query("outcome == 'mean'")
    s = table("scenario_changes").query("outcome == 'mean' and lead == 0 and issues == 'all' and model == 'large'")
    fig = F.figure(111.0, 50.0)
    for k, (season, title) in enumerate([("summer", "Summer"), ("winter", "Winter"), ("year", "Full year")]):
        ax = F.axes_mm(fig, 13.0 + k * 33.0, 13.5, 30.0, 31.0)
        N.style_axis(ax)
        ax.axhline(0, **N.REFERENCE_LINE)
        for i, g in enumerate(FOUR):
            q = t[t.season.eq(season) & t.group.eq(g)].groupby("level").change.agg(["median", "min", "max"])
            colour, marker, filled, _ = GROUP[g]
            x = np.arange(3) + (i - 1.5) * 0.17
            ax.vlines(x, q["min"], q["max"], color=colour, lw=LW, zorder=3)
            mark(ax, x, q["median"], (colour, marker, filled), ms=4.0)
        ax.set(xlim=(-0.5, 2.5), xticks=range(3), ylim=(-6, 21), yticks=[-5, 0, 5, 10, 15, 20])
        ax.set_xticklabels(["2 °C", "3 °C", "4 °C"])
        ax.text(0, 1.02, title, transform=ax.transAxes, fontsize=LABEL, va="bottom")
        if k:
            ax.set_yticklabels([])
        else:
            ax.set_ylabel("Change in demand\n(% of mean demand)", linespacing=1.05)
        if k == 1:
            ax.set_xlabel("Global warming since pre-industrial times", labelpad=1.5)
    items = []
    for g, name in zip(FOUR, ["acute without CHP", "acute with CHP", "other inpatient", "other clinical"]):
        colour, marker, filled, _ = GROUP[g]
        items.append((Line2D([], [], ls="none", marker=marker, ms=4, mfc=colour if filled else "#FFFFFF", mec=colour, mew=0.8), name))
    legend(fig, items, ncol=4)
    N.save(fig, "scenario_climate", data=t)
    return s


def sites():
    """Distribution over the sites of the change of summer demand at 4 deg C: full, place alone, site alone."""
    t = pd.read_parquet(HOME / "private/place_and_site_values.parquet").query("climate == 'g4' and season == 'summer'")
    fig = F.figure(54.0, 50.0)
    ax = F.axes_mm(fig, 13.0, 13.5, 39.5, 31.0)
    N.style_axis(ax)
    ax.axhline(0, **N.REFERENCE_LINE)
    rng = np.random.default_rng(2)
    for i, c in enumerate(["both", "site", "place"]):
        for g, (colour, marker) in enumerate(zip(N.GROUP3.values(), N.GROUP3_MARKER.values())):
            v = t[c][t.service.eq(g)].to_numpy()
            ax.plot(i + rng.uniform(-0.28, 0.28, len(v)), v, ls="none", marker=marker, ms=2.6, mfc=colour, mec="#FFFFFF", mew=0.2, zorder=3)
    ax.set(xlim=(-0.5, 2.5), xticks=range(3), ylim=(-7, 37), yticks=[0, 10, 20, 30])
    ax.set_xticklabels(["as\nprojected", "same\nwarming", "same\nreaction"], linespacing=1.0)
    ax.set_ylabel("Change in summer demand\n(% of mean demand)", linespacing=1.05)
    N.save(fig, "scenario_sites")


def heatpumps():
    t = table("annual_peak").query("group == 'Sites with gas, without CHP'")
    fig = F.figure(81.0, 46.0)
    ax = F.axes_mm(fig, 13.0, 12.5, 66.5, 31.5)
    N.style_axis(ax)
    names = {"today": "Test\nperiod", "events": "Extreme\nweather", "g2": "2 °C", "g3": "3 °C", "g4": "4 °C"}
    for i, w in enumerate(names):
        for k, (case, fc) in enumerate([("today", "#B8B8B8"), ("heat pumps", "#0072B2")]):
            r = t[t.weather.eq(w) & t.case.eq(case)].iloc[0]
            ax.bar(i + (k - 0.5) * 0.36, 100 * r.ratio_median, width=0.34, color=fc, lw=0, zorder=3)
    ax.set(xticks=range(5), ylim=(0, 230), yticks=[0, 100, 200], ylabel="Highest peak of the year\n(% of today)")
    ax.set_xticklabels(names.values(), linespacing=1.0)
    ax.tick_params(axis="x", length=0)
    from matplotlib.patches import Patch

    legend(fig, [(Patch(fc="#B8B8B8"), "with gas heating as today"), (Patch(fc="#0072B2"), "gas replaced by heat pumps")], ncol=2)
    N.save(fig, "extra_heatpumps", data=t)


def irradiance():
    m, t = table("irradiance_measured"), table("irradiance").query("outcome == 'mean' and lead == 0 and effect == 'sun'")
    fig = F.figure(168.0, 50.0)
    order = [x for x in MODELS if x in set(t.model)]
    for k, season in enumerate(("summer", "winter")):
        ax = F.axes_mm(fig, 13.0 + k * 80.0, 14.5, 73.5, 30.5)
        N.style_axis(ax)
        ax.axhline(0, **N.REFERENCE_LINE)
        for i, g in enumerate(FOUR):
            r = m[m.season.eq(season) & m.group.eq(g)].iloc[0]
            step = r.p90 - r.p10
            series = [("relation", r.slope * step, r.lo * step, r.hi * step)]
            series += [(x, *t[t.season.eq(season) & t.group.eq(g) & t.model.eq(x)].iloc[0][["change", "lo", "hi"]]) for x in order]
            for q, (x, c, lo, hi) in enumerate(series):
                _, colour, _, marker, filled = MODELS[x]
                p = i + (q - (len(series) - 1) / 2) * 0.13
                ax.vlines(p, lo, hi, color=colour, lw=LW, zorder=3)
                mark(ax, p, c, (colour, "o" if x == "relation" else marker, filled), ms=3.8)
        ax.set(xlim=(-0.5, 3.5), xticks=range(4), ylim=(-24, 7), yticks=[-20, -10, 0])
        ax.set_xticklabels([GROUP[g][3] for g in FOUR], linespacing=1.0)
        ax.tick_params(axis="x", length=0)
        ax.text(0, 1.02, ["June to August", "December to February"][k], transform=ax.transAxes, fontsize=LABEL, va="bottom")
        if not k:
            ax.set_ylabel("Sunny minus cloudy day\n(% of mean demand)", linespacing=1.05)
    items = [(Line2D([], [], ls="none", marker="o", ms=3.8, color="#000000"), "meter readings")] + [handle(x) for x in order]
    legend(fig, items, ncol=7)
    N.save(fig, "extra_irradiance", data=t)


def rehearsal():
    """Hottest days of three hidden summers: measured and predicted from earlier or other readings, by estimator."""
    t = table("rehearsal").query("season == 'summer' and group == 'All without acute CHP'")
    t = pd.concat([t.query("year == 2023 and scheme == 'left out'"), t.query("year > 2023 and scheme == 'forward'")])
    show = {
        "regression, one slope above 16": ("One slope above 16 °C", R["statistical"], "X", False),
        "regression, day only": ("Slope changes at 20 °C", R["statistical"], "X", True),
        "double ML": ("Double machine learning", R["trained"], "s", False),
        "causal forest": ("Causal forest", R["trained"], "s", True),
        "LightGBM, weather exchanged": ("LightGBM", R["trained"], "D", False),
    }
    fig = F.figure(111.0, 56.0)
    items = []
    for p, (outcome, title, top) in enumerate([("y", "Daily mean", 15), ("peak", "Daily peak", 30)]):
        ax = F.axes_mm(fig, 15.0 + 50.5 * p, 16.5, 43.5, 33.5)
        N.style_axis(ax)
        for x, year in enumerate((2023, 2024, 2025)):
            g = t[t.outcome.eq(outcome) & t.year.eq(year)].set_index("estimator")
            m = g.measured.iloc[0]
            ax.plot([x - 0.4, x + 0.4], [m, m], color="#000000", lw=1.3, solid_capstyle="butt", zorder=2)
            for k, (key, (_, colour, marker, filled)) in enumerate(show.items()):
                u = x + (k - 2) * 0.15
                e = g.loc[key]
                ax.vlines(u, m - e.error_hi, m - e.error_lo, color=colour, lw=0.6, zorder=3)
                mark(ax, u, e.predicted, (colour, marker, filled), ms=3.8)
        ax.set(xlim=(-0.6, 2.6), xticks=range(3), xticklabels=[2023, 2024, 2025], ylim=(-top / 15, top), yticks=np.linspace(0, top, 4))
        ax.axhline(0, **N.REFERENCE_LINE)
        ax.set_title(title, loc="left", fontsize=LABEL, pad=3)
        ax.set_xlabel("Hidden summer", labelpad=1.5)
        if p == 0:
            ax.set_ylabel("Hottest minus other days\n(% of mean demand)")
    items = [(Line2D([], [], color="#000000", lw=1.3), "Meter readings")]
    for label, colour, marker, filled in show.values():
        items.append((Line2D([], [], ls="none", marker=marker, ms=3.8, mfc=colour if filled else "#FFFFFF", mec=colour, mew=0.7), label))
    legend(fig, items, ncol=3)
    N.save(fig, "test_rehearsal", data=t)
    # Winters: daily mean only, same methods. The slope change at 20 deg C has no effect in winter; "regression" adds one at 4.
    t = table("rehearsal").query("season == 'winter' and group == 'All without acute CHP' and outcome == 'y'")
    t = pd.concat([t.query("year == 2024 and scheme == 'left out'"), t.query("year > 2024 and scheme == 'forward'")])
    fig = F.figure(54.0, 56.0)
    ax = F.axes_mm(fig, 13.0, 16.5, 39.5, 33.5)
    N.style_axis(ax)
    ax.axhline(0, **N.REFERENCE_LINE)
    for x, year in enumerate((2024, 2025, 2026)):
        g = t[t.year.eq(year)].set_index("estimator")
        m = g.measured.iloc[0]
        ax.plot([x - 0.4, x + 0.4], [m, m], color="#000000", lw=1.3, solid_capstyle="butt", zorder=2)
        for k, key in enumerate([q for q in show if q != "regression, one slope above 16"]):
            _, colour, marker, filled = show[key]
            u = x + (k - 1.5) * 0.18
            e = g.loc[key]
            ax.vlines(u, m - e.error_hi, m - e.error_lo, color=colour, lw=0.6, zorder=3)
            mark(ax, u, e.predicted, (colour, marker, filled), ms=3.8)
    ax.set(xlim=(-0.6, 2.6), xticks=range(3), xticklabels=["2023 to\n2024", "2024 to\n2025", "2025 to\n2026"], ylim=(-1.5, 22.5), yticks=[0, 5, 10, 15, 20])
    ax.set_title("Daily mean", loc="left", fontsize=LABEL, pad=3)
    ax.set_xlabel("Hidden winter", labelpad=1.5)
    ax.set_ylabel("Coldest minus other days\n(% of mean demand)")
    N.save(fig, "test_rehearsal_cold", data=t)


def power():
    """Simulated outcome of the test with the readings of summer 2026, for two possible reactions to new heat."""
    t = table("power_2026").query("case != 'rehearsal 2025'")
    fig = F.figure(54.0, 50.0)
    ax = F.axes_mm(fig, 13.0, 12.5, 39.5, 32.0)
    N.style_axis(ax)
    ax.axhline(0, **N.REFERENCE_LINE)
    for x, o in enumerate(("y", "peak")):
        for k, (case, filled) in enumerate([("continues", True), ("stops", False)]):
            r = t[t.outcome.eq(o) & t.case.eq(case)].iloc[0]
            ax.vlines(x + (k - 0.5) * 0.3, r.lo, r.hi, color="#000000", lw=LW, zorder=3)
            mark(ax, x + (k - 0.5) * 0.3, r.slope, ("#000000", "o", filled), ms=4.2)
    ax.set(xlim=(-0.6, 1.6), xticks=[0, 1], xticklabels=["Daily mean", "Daily peak"], ylim=(-4, 8), yticks=[-4, -2, 0, 2, 4, 6, 8])
    ax.set_ylabel("Slope above earlier heat\n(% of mean demand per °C)", linespacing=1.05)
    items = [(Line2D([], [], ls="none", marker="o", ms=4, mfc=fc, mec="#000000", mew=0.75), name) for fc, name in (("#000000", "keeps rising"), ("#FFFFFF", "stops rising"))]
    legend(fig, items, ncol=2)
    N.save(fig, "test_power", data=t)


def rarity():
    """Temperature of the hottest days in 240 simulated summers of the present climate and in summer 2026."""
    t = table("simulated_summers").query("climate == 1.5")
    now = table("rare_summers").query("climate == 'summer 2026'").temperature.iloc[0]
    fig = F.figure(54.0, 50.0)
    ax = F.axes_mm(fig, 13.0, 12.5, 39.5, 32.0)
    N.style_axis(ax)
    ax.hist(t.temperature, bins=np.arange(17, 27.1, 0.5), color="#B8B8B8", lw=0, rwidth=0.92, zorder=2)
    ax.axvline(now, color=HOT, lw=1.3, zorder=3)
    ax.set(xlim=(16.5, 27.5), xticks=[18, 20, 22, 24, 26], ylabel="Number of summers", xlabel="Temperature of the hottest days (°C)")
    ax.xaxis.labelpad = 1.5
    from matplotlib.patches import Patch

    legend(fig, [(Patch(fc="#B8B8B8"), "simulated"), (Line2D([], [], color=HOT, lw=1.3), "2026")], ncol=2)
    N.save(fig, "summer_rarity", data=t)


def climates():
    """Demand on the hottest days of summer 2026 if the same days came in an earlier or a warmer climate."""
    t = table("summer_2026_climates")
    order = [c for c in ("1950-1969", "2", "3", "4") if c in set(t.climate.astype(str))]
    name = {"1950-1969": "1950–1969", "2": "2 °C", "3": "3 °C", "4": "4 °C"}
    fig = F.figure(111.0, 50.0)
    for p, (outcome, title, low, top) in enumerate([("y", "Daily mean", -10, 15), ("peak", "Daily peak", -20, 30)]):
        ax = F.axes_mm(fig, 15.0 + 50.5 * p, 12.5, 43.5, 32.0)
        N.style_axis(ax)
        ax.axhline(0, **N.REFERENCE_LINE)
        for k, g in enumerate([FOUR[0], FOUR[2], FOUR[3]]):
            u = t[t.outcome.eq(outcome) & t.group.eq(g)].assign(climate=lambda z: z.climate.astype(str)).set_index("climate").loc[order]
            x = np.arange(len(order)) + (k - 1) * 0.2
            colour, marker, filled, _ = GROUP[g]
            ax.vlines(x, u.lo, u.hi, color=colour, lw=0.7, zorder=2)
            mark(ax, x, u.change, (colour, marker, filled), ms=3.8)
        ax.set(xlim=(-0.5, len(order) - 0.5), xticks=range(len(order)), xticklabels=[name[c] for c in order], ylim=(low, top))
        ax.set_title(title, loc="left", fontsize=LABEL, pad=3)
        ax.set_xlabel("Climate of the same summer", labelpad=1.5)
        if p == 0:
            ax.set_ylabel("Change on the hottest days\n(% of mean demand)")
    items = []
    for g in (FOUR[0], FOUR[2], FOUR[3]):
        colour, marker, filled, _ = GROUP[g]
        label = {FOUR[0]: "acute without CHP", FOUR[2]: "other inpatient", FOUR[3]: "other clinical"}[g]
        items.append((Line2D([], [], ls="none", marker=marker, ms=3.8, mfc=colour, mec=colour), label))
    legend(fig, items, ncol=3)
    N.save(fig, "summer_climates", data=t)


def main():
    done = set(table("scenario_changes").query("scenario == 's2026'").model)
    print("scenario models without event runs:", [m for m in MODELS if m not in done] or "none")
    response_steps()
    response_days()
    response_ratio()
    response_exchange()
    response_record()
    scenario_maps()
    scenario_weather()
    spells()
    spells("peak", "extra_spells_peak")
    climate()
    sites()
    heatpumps()
    rehearsal()
    power()
    climates()
    rarity()
    irradiance()


if __name__ == "__main__":
    main()
