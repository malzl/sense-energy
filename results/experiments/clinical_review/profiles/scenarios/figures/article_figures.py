"""Panels of the two draft figures of the article: extreme heat and cold (x_*), buildings and vulnerable places (v_*).

    .venv/bin/python article_figures.py [name ...]      writes out/art_<name>.pdf at print size
Data: hospital_extremes/resilience.py, readings_only.py, full_distribution.py, likelihood.py; hospital_places/vulnerability.py, city_heat.py;
estates/bad_condition.py. Site values (x_plane, x_check, v_response) are shown without names, as in the other figures of the article.
"""

import sys

import matplotlib.pyplot as plt
from main_figure import PAPER, SHOWN, MPath, edges, england
from matplotlib.cm import ScalarMappable
from matplotlib.colors import BoundaryNorm, ListedColormap
from matplotlib.patches import PathPatch, Rectangle
from night import (
    CHANGE,
    G3,
    HOME,
    LABEL,
    LW,
    STYLE,
    TICK,
    F,
    Line2D,
    N,
    Patch,
    mark,
    np,
    pd,
    score,
    table,
    title,
)
from panels import COLD, HOT
from report_figures import BLACK, GREY, dot, inside

LIMIT, SAFE = 5, "#EDEDED"
SHORT = ["acute", "other inpatient", "other clinical"]
CLASS = {"neither": "#D5D5D5", "heat only": HOT, "cold only": COLD, "both": "#6A3D9A"}
NIGHT = "#6A3D9A"


def bend(v):
    """Scale of all site values: linear near zero, logarithmic for large changes."""
    return np.arcsinh(np.asarray(v, float) / 8)


def sites():
    d = pd.read_parquet(HOME / "private/resilience_sites.parquet")
    d["g"] = d.group.map({"Acute, with CHP": G3[0], "Acute, without CHP": G3[0], "Other inpatient": G3[1], "Other clinical": G3[2]})
    return d


def weigh(d, seed=5, draws=2000):
    p = pd.read_csv(HOME.parents[2] / "hospital_forecast_v2/roster.csv").drop_duplicates("site").set_index("site").trust
    code, names = pd.factorize(d.site.map(p))
    w = np.random.default_rng(seed).exponential(size=(draws, len(names)))
    w[0] = 1
    return w[:, code]


def outline(eng):
    return MPath.make_compound_path(*[MPath(np.asarray(p.exterior.coords)[:, :2]) for p in getattr(eng.iloc[0], "geoms", [eng.iloc[0]])])


def bar(fig, c, box, label, ticks, extend):
    cb = fig.colorbar(c, cax=F.axes_mm(fig, *box), orientation="horizontal", ticks=ticks, extend=extend, extendfrac=0.1)
    cb.set_label(label, fontsize=LABEL, labelpad=1.0)
    cb.outline.set_linewidth(N.LW["axis"] * 0.8)
    cb.ax.minorticks_off()
    cb.ax.tick_params(labelsize=TICK, length=1.5, width=N.LW["tick"], pad=1.0)


def x_maps():
    """Mean temperature on the hottest and coldest 5% of days of the two extreme seasons."""
    with np.load(HOME / "event_maps.npz") as z:
        values, (X, Y) = [z["s2026"], z["w2010"]], edges(z["lat"], z["lon"])
    eng = england()
    x0, y0, x1, y1 = eng.total_bounds
    pad, w, tall = 6000, 28.5, 47.0
    h = w * (y1 - y0 + 2 * pad) / (x1 - x0 + 2 * pad)
    shape, fig = outline(eng), F.figure(66.0, tall)
    for j, (levels, name, ab, ticks, text) in enumerate(((np.arange(18, 28.1, 2.0), "YlOrRd", (0.05, 0.85), [18, 22, 26], "Hottest days, 2026"), (np.arange(-8, 2.1, 2.0), "Blues_r", (0.1, 0.9), [-8, -4, 0], "Coldest days, 2010 to 2011"))):
        n = len(levels) + 1
        cmap, norm = ListedColormap(plt.get_cmap(name)(np.linspace(*ab, n))), BoundaryNorm(levels, n, extend="both")
        ax = F.axes_mm(fig, 0.5 + j * 34.5, tall - 4.2 - h, w, h)
        m = ax.pcolormesh(X, Y, values[j], cmap=cmap, norm=norm, rasterized=True)
        clip = PathPatch(shape, transform=ax.transData, fc="none", ec="none")
        ax.add_patch(clip)
        m.set_clip_path(clip)
        eng.boundary.plot(ax=ax, color="#1A1A1A", linewidth=0.35)
        ax.set(xlim=(x0 - pad, x1 + pad), ylim=(y0 - pad, y1 + pad), aspect="equal")
        ax.axis("off")
        ax.text(0.0, 1.01, text, transform=ax.transAxes, ha="left", va="bottom", fontsize=LABEL)
        bar(fig, ScalarMappable(norm=norm, cmap=cmap), (3.0 + j * 34.5, 7.4, 23.0, 1.6), "Mean temperature (°C)", ticks, "both")
    N.save(fig, "art_x_maps")


def x_temperatures():
    """Daily temperatures of all sites in the test period and in the extreme seasons; solid parts are the most extreme 5% of days."""
    t = table("event_temperatures")
    rows = {"summer": [("realised", "2025\n(test period)"), ("s2026", "2026")], "winter": [("realised", "2025 to 2026\n(test period)"), ("w2010", "2010 to 2011")]}
    fig, top = F.figure(98.0, 47.0), t.density.max()
    for season, colour, text, x, w, lim in (("summer", HOT, "June to August", 16.0, 30.5, (8, 33)), ("winter", COLD, "December to February", 66.0, 30.5, (-13, 15))):
        s, order = t[t.season.eq(season)], rows[season]
        n = len(order)
        ax = F.axes_mm(fig, x, 9.0, w, 33.5)
        N.style_axis(ax)
        size = 1.0 / top
        for i, (name, _) in enumerate(order):
            q, c = s[s["name"].eq(name)], GREY if name == "realised" else colour
            ax.fill_between(q.temperature, -i, -i + size * q.density, color="#FFFFFF", lw=0, zorder=1.8 + i)
            ax.fill_between(q.temperature, -i, -i + size * q.density, color=c, alpha=0.3, lw=0, zorder=2 + i)
            ax.fill_between(q.temperature, -i, -i + size * q.extreme, color=c, lw=0, zorder=2.2 + i)
            ax.plot(q.temperature, -i + size * q.density, color=c, lw=0.7, zorder=2.4 + i)
        ax.set(xlim=lim, ylim=(-n + 0.95, 1.05), yticks=[-i + 0.12 for i in range(n)], xlabel="Daily mean temperature (°C)")
        ax.set_yticklabels([v for _, v in order], linespacing=1.0)
        ax.tick_params(axis="y", length=0)
        ax.spines["left"].set_visible(False)
        title(ax, text)
    N.save(fig, "art_x_temperatures")


def spread(ax, at, v, colour, marker, u, horizontal):
    """Violin and points of one group with its mean and 95% interval (trusts weighted at random)."""
    N.distribution(ax, at, bend(v), colour, width=0.86, median=False, horizontal=horizontal, point_size=1.6)
    m = (u @ v) / u.sum(1)
    lo, hi = np.percentile(m[1:], [2.5, 97.5])
    xy = (lambda a, b: (b, a)) if horizontal else (lambda a, b: (a, b))
    ax.plot(*xy([at, at], bend([lo, hi])), **N.INTERVAL)
    ax.plot(*xy([at], bend([m[0]])), **N.MEAN_MARKER)


TICKS = [-10, 0, 10, 20, 50, 100]


def names(ticks):
    return [f"{v}".replace("-", "\N{MINUS SIGN}") for v in ticks]


def x_plane():
    """Change in demand in extreme heat and in extreme cold at each site, with the distribution of each clinical group."""
    d, S = sites(), 57.0
    u = weigh(d)
    fig = F.figure(86.0, 84.0)
    ax = F.axes_mm(fig, 12.5, 9.5, S, S)
    N.style_axis(ax)
    xlim, ylim = bend([-19, 72]), bend([-10, 125])
    ax.add_patch(Rectangle((xlim[0], ylim[0]), bend(LIMIT) - xlim[0], bend(LIMIT) - ylim[0], fc=SAFE, ec="none", zorder=0))
    ax.axvline(bend(LIMIT), **N.REFERENCE_LINE)
    ax.axhline(bend(LIMIT), **N.REFERENCE_LINE)
    for g in reversed(G3):
        q, (c, m, _) = d[d.g.eq(g)], STYLE[g]
        ax.scatter(bend(q.heat), bend(q.cold), s=(3.9 * N.MARKER_SCALE[m]) ** 2, marker=m, c=c, linewidths=0.35, edgecolors="white", zorder=3)
    ticks = [v for v in TICKS if v < 72]
    ax.set(xlim=xlim, ylim=ylim, xticks=bend(ticks), yticks=bend(TICKS), xlabel="Change on the hottest days (% of mean demand)", ylabel="Change on the coldest days (% of mean demand)")
    ax.set_xticklabels(names(ticks))
    ax.set_yticklabels(names(TICKS))
    up, side = F.axes_mm(fig, 12.5, 9.5 + S + 1.0, S, 13.0), F.axes_mm(fig, 12.5 + S + 1.0, 9.5, 13.0, S)
    for i, g in enumerate(G3):
        k, (c, m, _) = d.g.eq(g).to_numpy(), STYLE[g]
        spread(up, 2 - i, d.heat.to_numpy()[k], c, m, u[:, k], True)
        spread(side, i, d.cold.to_numpy()[k], c, m, u[:, k], False)
    up.axvline(bend(LIMIT), **N.REFERENCE_LINE)
    side.axhline(bend(LIMIT), **N.REFERENCE_LINE)
    up.set(xlim=xlim, ylim=(-0.6, 2.6))
    side.set(ylim=ylim, xlim=(-0.6, 2.6))
    for b in (up, side):
        b.axis("off")
    N.save(fig, "art_x_plane")


def x_shares():
    """Sites whose demand rises by at least 5% in heat, in cold, in both or in neither."""
    d = sites()

    def split(h, c):
        k = np.isfinite(h) & np.isfinite(c)
        a, b = h[k] >= LIMIT, c[k] >= LIMIT
        return [100 * v.mean() for v in (~a & ~b, a & ~b, ~a & b, a & b)]

    h, c = d.heat.to_numpy(), d.cold.to_numpy()
    p, q = (h >= LIMIT).mean(), (c >= LIMIT).mean()
    rows = [("all sites, forecasts", split(h, c)), ("all sites, readings", split(d.heat_readings.to_numpy(), d.cold_readings.to_numpy())), ("if unrelated", [100 * v for v in ((1 - p) * (1 - q), p * (1 - q), (1 - p) * q, p * q)])]
    rows += [(n, split(h[d.g.eq(g)], c[d.g.eq(g)])) for n, g in zip(SHORT, G3, strict=True)]
    fig = F.figure(78.0, 41.0)
    ax = F.axes_mm(fig, 25.0, 9.0, 51.0, 24.5)
    N.style_axis(ax)
    y = np.arange(len(rows)) + np.repeat([0, 0.45], 3)
    for (_, v), yy in zip(rows, y, strict=True):
        left = 0.0
        for x, colour in zip(v, CLASS.values(), strict=True):
            ax.barh(yy, x, left=left, height=0.7, color=colour, ec="white", lw=0.5)
            left += x
    ax.set(ylim=(y[-1] + 0.5, -0.5), yticks=y, xlim=(0, 100), xticks=[0, 25, 50, 75, 100], xlabel="Share of the sites (%)")
    ax.set_yticklabels([n for n, _ in rows])
    ax.tick_params(axis="y", length=0)
    fig.text(25.0 / 78.0, 40.4 / 41.0, "Increase of 5% or more in", ha="left", va="top", fontsize=LABEL)
    fig.legend([Patch(fc=v) for v in CLASS.values()], ["neither", "only heat", "only cold", "both"], loc="upper left", bbox_to_anchor=(25.0 / 78.0, 36.7 / 41.0), ncol=4, frameon=False, borderpad=0, borderaxespad=0, fontsize=TICK, handlelength=0.9, handletextpad=0.35, columnspacing=1.0)
    N.save(fig, "art_x_shares")


def x_check():
    """Change of each site in the meter readings (extreme days of 2023 to 2026) and in the forecasts for the extreme seasons."""
    d = sites()
    fig = F.figure(78.0, 40.0)
    for k, (side, text) in enumerate((("heat", "Hottest days"), ("cold", "Coldest days"))):
        ax = F.axes_mm(fig, 12.5 + k * 34.0, 8.5, 29.0, 27.5)
        N.style_axis(ax)
        lim = bend([-21, 125])
        ax.plot(lim, lim, **N.REFERENCE_LINE)
        for g in reversed(G3):
            q, (c, m, _) = d[d.g.eq(g)], STYLE[g]
            ax.scatter(bend(q[f"{side}_readings"]), bend(q[side]), s=(3.1 * N.MARKER_SCALE[m]) ** 2, marker=m, c=c, linewidths=0.3, edgecolors="white", zorder=3)
        show = [-10, 0, 10, 50]
        ax.set(xlim=lim, ylim=lim, xticks=bend(show), yticks=bend(show), xlabel="Meter readings (%)")
        ax.set_xticklabels(names(show))
        ax.set_yticklabels(names(show) if not k else [])
        if not k:
            ax.set_ylabel("Forecasts (%)")
        title(ax, text)
    N.save(fig, "art_x_check")


def x_total():
    """Average site against the sum of the sites: meter readings with interval, forecasts of Chronos-3 Large for the two extreme seasons."""
    r = pd.read_csv(HOME / "readings_contrasts.csv").set_index(["group", "side"])
    f = pd.read_csv(HOME / "audit_20261228/common_dates.csv").query("selection == 'main' and model == 'large'").set_index(["event", "group"])
    rows = [("All sites", "all", "equal"), ("All sites, demand-weighted", "all", "weighted"), ("Without acute CHP, demand-weighted", "without_acute_CHP", "weighted")]
    fig = F.figure(52.0, 42.0)
    ax = F.axes_mm(fig, 12.0, 10.5, 39.0, 27.5)
    N.style_axis(ax)
    ax.axhline(0, **N.REFERENCE_LINE)
    for i, (g, part, col) in enumerate(rows):
        for q, (side, event, c) in enumerate((("heat", "s2026", HOT), ("cold", "w2010", COLD))):
            v, x = r.loc[(g, side)], i + (q - 0.5) * 0.36
            ax.vlines(x - 0.06, v.lo, v.hi, color=c, lw=LW, zorder=3)
            mark(ax, x - 0.06, v.change, (c, "o", True), ms=3.9)
            mark(ax, x + 0.09, f.loc[(event, part), col], (c, "D", False), ms=3.6)
    ax.set(xlim=(-0.5, 2.5), xticks=range(3), ylim=(-2, 44), yticks=[0, 10, 20, 30, 40])
    ax.set_xticklabels(["average\nsite", "sum of\nall sites", "without\nacute CHP"], linespacing=0.95)
    ax.tick_params(axis="x", length=0)
    ax.set_ylabel(CHANGE, linespacing=1.05)
    inside(ax, [dot(HOT, "heat"), dot(COLD, "cold"), dot(BLACK, "readings"), dot(BLACK, "forecasts", "D", "white")], loc="upper right", ncol=2, columnspacing=0.8)
    title(ax, "Average and total")
    N.save(fig, "art_x_total")


def x_quantiles():
    """Change of every quantile of the daily peak in the extreme seasons, Chronos-3 Base."""
    t = table("distribution_shift").query("outcome == 'peak' and days == 'extreme' and level >= 0.01 and level <= 0.991 and model == 'base'")
    fig = F.figure(61.0, 42.0)
    for k, (event, text) in enumerate([("s2026", "Hottest days"), ("w2010", "Coldest days")]):
        ax = F.axes_mm(fig, 12.0 + k * 25.5, 10.5, 22.0, 27.5)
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
    N.save(fig, "art_x_quantiles")


def x_past():
    """Share of days in the climate of 1950 to 1969 with the demand that is exceeded on 5% of days today."""
    t = table("likelihood").query("measure == 'days' and past == 'past'")
    rows = [("All sites", N.PAIR_INK, "D", False), ("Acute", *STYLE[G3[0]]), ("Other inpatient", *STYLE[G3[1]]), ("Other clinical", *STYLE[G3[2]])]
    fig = F.figure(49.0, 42.0)
    ax = F.axes_mm(fig, 12.0, 10.5, 36.0, 27.5)
    N.style_axis(ax)
    ax.axhline(5, **N.REFERENCE_LINE)
    for k, season in enumerate(("summer", "winter")):
        for i, (g, *style) in enumerate(rows):
            r, x = t[t.season.eq(season) & t.group.eq(g)].iloc[0], k + (i - 1.5) * 0.19
            ax.vlines(x, r.before_lo, r.before_hi, color=style[0], lw=LW, zorder=3)
            mark(ax, x, r.before, tuple(style), ms=3.8)
    ax.set_yscale("log")
    ax.set(xlim=(-0.5, 1.5), xticks=[0, 1], ylim=(0.15, 35), yticks=[0.2, 0.5, 1, 2, 5, 10, 20])
    ax.set_yticklabels(["0.2", "0.5", "1", "2", "5", "10", "20"])
    ax.minorticks_off()
    ax.set_xticklabels(["summer", "winter"])
    ax.tick_params(axis="x", length=0)
    ax.set_ylabel("Share of days\n1950 to 1969 (%)", linespacing=1.05)
    inside(ax, [dot(BLACK, "all sites", "D", "white"), (Line2D([], [], color=GREY, lw=0.7, ls=(0, (3, 2))), "today")], loc="lower right", handlelength=1.5)
    title(ax, "Days with high demand")
    N.save(fig, "art_x_past")


def key(name, more=()):
    fig = F.figure(168.0, 4.0)
    items = [(Line2D([], [], ls="none", marker=STYLE[g][1], ms=4, color=STYLE[g][0]), n) for g, n in zip(G3, SHORT, strict=True)] + list(more)
    fig.legend(*zip(*items, strict=True), loc="center", bbox_to_anchor=(0.5, 0.5), ncol=len(items), frameon=False, borderpad=0, borderaxespad=0, fontsize=TICK, handletextpad=0.4, columnspacing=1.8, handlelength=1.4)
    N.save(fig, name)


def x_key():
    m = N.MEAN_MARKER
    key("art_x_key", [(Line2D([], [], color=BLACK, lw=0.9, marker="D", ms=3.4, mfc="white", mew=0.7), "mean and 95% interval of a group")] if m else [])


def v_maps():
    """Smoothed ranks of heat, building condition and people around NHS sites, and sites with two or three high ranks."""
    with np.load(HOME / "places/vulnerability_maps.npz") as z:
        m = {k: z[k] for k in z.files}
    eng = england()
    x0, y0, x1, y1 = eng.total_bounds
    pad, w = 6000, 33.5
    h = w * (y1 - y0 + 2 * pad) / (x1 - x0 + 2 * pad)
    shape, fig = outline(eng), F.figure(168.0, h + 13.6)
    X, Y = (np.r_[v - 2.5, v[-1] + 2.5] * 1000 for v in (m["x"], m["y"]))
    kinds = [("heat", "Hot days", "YlOrRd", (15, 85)), ("building", "Old buildings with severe backlog", "Greys", (15, 85)), ("people", "Older people and bad health", "Purples", (15, 85)), ("two", "Two or three high risks", "BuPu", (0, 50))]
    for k, (name, text, cmap, lim) in enumerate(kinds):
        ax = F.axes_mm(fig, 2.5 + k * 43.0, 9.4, w, h)
        c = ax.pcolormesh(X, Y, np.ma.masked_invalid(m[name]), cmap=plt.get_cmap(cmap).with_extremes(bad="#E4E4E4"), vmin=lim[0], vmax=lim[1], rasterized=True)
        clip = PathPatch(shape, transform=ax.transData, fc="none", ec="none")
        ax.add_patch(clip)
        c.set_clip_path(clip)
        eng.boundary.plot(ax=ax, color="#1A1A1A", linewidth=0.35)
        ax.set(xlim=(x0 - pad, x1 + pad), ylim=(y0 - pad, y1 + pad), aspect="equal")
        ax.axis("off")
        ax.text(0.0, 1.01, text, transform=ax.transAxes, ha="left", va="bottom", fontsize=LABEL)
        bar(fig, c, (5.0 + k * 43.0, 7.2, 29.0, 1.6), "Mean rank of the sites" if k < 3 else "Share of the sites (%)", [20, 50, 80] if k < 3 else [0, 25, 50], "both" if k < 3 else "max")
    N.save(fig, "art_v_maps")


def forest(ax, y, s, col, c, filled=True, ms=3.7, marker="o"):
    ax.hlines(y, s.lo, s.hi, color=c, lw=LW, zorder=3)
    mark(ax, s[col], y, (c, marker, filled), ms=ms)


def v_where():
    """Share of the sites in each group that are among the third with the most severe backlog per m2."""
    t = pd.read_csv(HOME / "places/condition_where.csv").query("measure == 'poor'").set_index("group")
    order = [("kind: acute", "acute"), ("kind: mental health", "mental health"), ("kind: community", "community"), ("kind: non-inpatient", "no inpatients"), ("region: South West", "South West"), ("region: London", "London"),
             ("region: North East And Yorkshire", "North East and Yorkshire"), ("region: Midlands", "Midlands"), ("region: East Of England", "East of England"), ("region: South East", "South East"), ("region: North West", "North West")]  # fmt: skip
    s, y = t.reindex([k for k, _ in order]), np.arange(11) + np.repeat([0, 0.6], [4, 7])
    fig = F.figure(78.0, 42.0)
    ax = F.axes_mm(fig, 33.0, 8.5, 43.0, 29.5)
    N.style_axis(ax)
    ax.axvline(100 / 3, **N.REFERENCE_LINE)
    forest(ax, y, s, "share", BLACK)
    ax.set(ylim=(y[-1] + 0.6, -0.6), yticks=y, xlim=(0, 85), xticks=[0, 20, 40, 60, 80], xlabel="Sites in the worst third (%)")
    ax.set_yticklabels([v for _, v in order])
    ax.tick_params(axis="y", length=0)
    title(ax, "Most severe backlog per m²")
    N.save(fig, "art_v_where")


def v_ratio():
    """Old sites with much severe backlog against other sites of the same kind and size."""
    t = pd.read_csv(HOME / "places/condition_consequences.csv").query("measure == 'alike'")
    order = [("floods", "floods"), ("unsuitable area", "unsuitable floor area"), ("sites with a clinical incident", "sites with a clinical incident"), ("sites with overheating", "sites with overheating"), ("heat", "energy for heating"), ("electricity", "electricity")]
    fig = F.figure(86.0, 42.0)
    ax = F.axes_mm(fig, 34.0, 8.5, 50.0, 29.5)
    N.style_axis(ax)
    ax.axvline(1, **N.REFERENCE_LINE)
    for q, (yr, filled) in enumerate((("2024_25", False), ("2025_26", True))):
        s = t[t.year.eq(yr)].set_index("what").reindex([k for k, _ in order])
        forest(ax, np.arange(6) + (q - 0.5) * 0.32, s, "ratio", BLACK, filled)
    ax.set_xscale("log")
    ax.set(ylim=(5.6, -0.6), yticks=range(6), xlim=(0.75, 11), xticks=[1, 2, 5, 10], xlabel="Ratio to other sites of the same type and size")
    ax.set_xticklabels(["1", "2", "5", "10"])
    ax.minorticks_off()
    ax.set_yticklabels([v for _, v in order])
    ax.tick_params(axis="y", length=0)
    inside(ax, [dot(BLACK, "2024 to 2025", face="white"), dot(BLACK, "2025 to 2026")], loc="lower right")
    title(ax, "Old sites with severe backlog")
    N.save(fig, "art_v_ratio")


def v_response():
    """Change in demand in extreme heat and cold against the building rank of the metered sites, with the median of each third."""
    d = sites()
    d = d[d.building.notna()].reset_index(drop=True)
    u = weigh(d)
    fig = F.figure(94.0, 40.0)
    for k, (side, text) in enumerate((("heat", "Hottest days"), ("cold", "Coldest days"))):
        ax = F.axes_mm(fig, 13.0 + k * 41.5, 8.5, 36.5, 27.5)
        N.style_axis(ax)
        ax.axhline(0, **N.REFERENCE_LINE)
        for g in reversed(G3):
            q, (col, m, _) = d[d.g.eq(g)], STYLE[g]
            ax.scatter(q.building, bend(q[side]), s=(3.3 * N.MARKER_SCALE[m]) ** 2, marker=m, c=col, linewidths=0.3, edgecolors="white", alpha=0.9, zorder=3)
        for lo in (0, 100 / 3, 200 / 3):
            j = np.flatnonzero((d.building > lo) & (d.building <= lo + 100 / 3 + 1e-6))
            v = d[side].to_numpy()[j]
            o = np.argsort(v)
            cum = np.cumsum(u[:, j][:, o], 1)
            med = v[o][(cum >= cum[:, -1:] / 2).argmax(1)]
            ax.plot([lo + 100 / 6] * 2, bend(np.percentile(med[1:], [2.5, 97.5])), **N.INTERVAL)
            ax.plot([lo + 100 / 6], bend([np.median(v)]), **N.MEAN_MARKER)
        ax.set(xlim=(0, 101), xticks=[0, 50, 100], ylim=bend([-22, 125]), yticks=bend(TICKS))
        ax.set_yticklabels(names(TICKS) if not k else [])
        if not k:
            ax.set_ylabel(CHANGE, linespacing=1.05)
        title(ax, text)
    fig.text((13.0 + 39.5) / 94.0, 0.8 / 40.0, "Building rank (100: oldest, most severe backlog)", ha="center", va="bottom", fontsize=LABEL)
    N.save(fig, "art_v_response")


def v_overlap():
    """Share of the sites in the highest third for two or three risks, and the share by chance."""
    t = pd.read_csv(HOME / "places/vulnerability_overlap.csv")
    order = [("heat and building", "heat and buildings"), ("building and people", "buildings and people"), ("heat and people", "heat and people"), ("all three", "all three")]
    fig = F.figure(70.0, 40.0)
    ax = F.axes_mm(fig, 27.0, 8.5, 41.5, 27.5)
    N.style_axis(ax)
    for q, (v, filled) in enumerate((("hot days", True), ("warm nights", False))):
        s = t[t.heat.eq(v)].set_index("overlap").reindex([k for k, _ in order])
        forest(ax, np.arange(4) + (q - 0.5) * 0.3, s, "share", HOT, filled)
    ax.vlines(s.chance, np.arange(4) - 0.38, np.arange(4) + 0.38, color=BLACK, lw=1.0)
    ax.set(ylim=(3.5, -0.5), yticks=range(4), xlim=(0, 22), xticks=[0, 5, 10, 15, 20], xlabel="Share of the sites (%)")
    ax.set_yticklabels([v for _, v in order])
    ax.tick_params(axis="y", length=0)
    inside(ax, [dot(HOT, "hot days"), dot(HOT, "warm nights", face="white"), (Line2D([], [], color=BLACK, ls="none", marker="|", ms=7, mew=1.0), "by chance")], loc="lower right")
    title(ax, "High risks at the same site")
    N.save(fig, "art_v_overlap")


def v_people():
    """People whose nearest acute hospital is in the highest third for hot days and for building condition."""
    t = pd.read_csv(HOME / "places/vulnerability_people.csv").query("risk == 'both'").set_index("who")
    order = [("all people", "all people"), ("aged 75 or over", "aged 75 or over"), ("in bad health", "in bad health"), ("most deprived fifth", "most deprived fifth"), ("second most deprived", "second"), ("middle fifth", "third"), ("second least deprived", "fourth"), ("least deprived fifth", "least deprived fifth")]
    s, y = t.reindex([k for k, _ in order]), np.arange(8) + np.repeat([0, 0.5], [3, 5])
    fig = F.figure(86.0, 37.0)
    ax = F.axes_mm(fig, 27.0, 8.5, 57.0, 24.5)
    N.style_axis(ax)
    forest(ax, y, s, "share", BLACK)
    ax.set(ylim=(y[-1] + 0.6, -0.6), yticks=y, xlim=(0, 31), xticks=[0, 10, 20, 30], xlabel="Share of people (%)")
    ax.set_yticklabels([v for _, v in order])
    ax.tick_params(axis="y", length=0)
    title(ax, "Nearest acute hospital with high heat and building risk")
    N.save(fig, "art_v_people")


def v_nights():
    """Warm nights and hot days that the heat of cities adds, by deprivation around the site."""
    t = pd.read_csv(HOME / "places/city_deprivation.csv")
    t = t[t.fifth.ne("most minus least")].assign(fifth=lambda x: x.fifth.astype(int))
    fig = F.figure(78.0, 37.0)
    ax = F.axes_mm(fig, 13.0, 8.5, 63.0, 24.5)
    N.style_axis(ax)
    ax.axhline(0, **N.REFERENCE_LINE)
    for k, (name, c) in enumerate((("warm", NIGHT), ("hot", HOT))):
        s = t[t.extra.eq(name)].sort_values("fifth")
        x = s.fifth + (k - 0.5) * 0.24
        ax.vlines(x, s.lo, s.hi, color=c, lw=LW, zorder=3)
        mark(ax, x, s.value, (c, "o", True), ms=3.8)
    ax.set(xlim=(0.5, 5.5), xticks=range(1, 6), ylim=(-0.8, 13), yticks=[0, 5, 10], xlabel="Deprivation around the site (fifths)", ylabel="Extra days in a summer")
    ax.set_xticklabels(["least", "second", "third", "fourth", "most"])
    ax.tick_params(axis="x", length=0)
    inside(ax, [dot(NIGHT, "warm nights"), dot(HOT, "hot days")], loc="upper left")
    title(ax, "Effect of city heat")
    N.save(fig, "art_v_nights")


def v_key():
    key("art_v_key", [(Line2D([], [], color=BLACK, lw=0.9, marker="D", ms=3.4, mfc="white", mew=0.7), "median and 95% interval of a third of the sites")])


PANELS = {k: v for k, v in globals().items() if k[:2] in ("x_", "v_") and callable(v)}

if __name__ == "__main__":
    for name in sys.argv[1:] or PANELS:
        PANELS[name]()
