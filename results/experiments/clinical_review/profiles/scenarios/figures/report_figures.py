"""Panels of the two-layer report: what the data show (d_*), what only forecasts show (f_*), groups of hospitals and estates data (e_*).

    .venv/bin/python report_figures.py [name ...]      writes out/rep_<name>.pdf at print size
Data: readings_only.py, spell_results.py, tail_quality.py, often_and_size.py, group_transfer.py, estates/eric_money.py and who_does_well.py;
common dates from audit_20261228. No panel shows a single site.
"""

import sys

import matplotlib.pyplot as plt
from matplotlib.cm import ScalarMappable
from matplotlib.colors import TwoSlopeNorm

from night import CHANGE, F, G3, HOME, LABEL, LW, MODELS, N, STYLE, TICK, Line2D, Patch, legend, mark, np, pd, point, table, title
from panels import COLD, HOT, ROOT

BLUE, GREY, BLACK = N.ROLE["foundation"], "#7A7A7A", "#000000"
MONEY = ROOT / "results/experiments/estates/money"
FOUR = ["Acute, with CHP", "Acute, without CHP", "Other inpatient", "Other clinical"]
ROWS = [
    ("All sites", "all sites, equal weights"), ("All sites, demand-weighted", "all sites, demand weights"), ("Without acute CHP, demand-weighted", "without acute CHP, demand weights"),
    ("Acute, with CHP", "acute with CHP"), ("Acute, without CHP", "acute without CHP"), ("Other inpatient", "other inpatient"), ("Other clinical", "other clinical"),
]  # fmt: skip


def money(name):
    return pd.read_csv(MONEY / f"{name}.csv")


def inside(ax, items, **kw):
    kw = dict(loc="upper right", frameon=False, borderpad=0, borderaxespad=0.2, fontsize=TICK, handlelength=1.2, handletextpad=0.4, labelspacing=0.25) | kw
    ax.legend(*zip(*items), **kw)


def dot(c, name, marker="o", face=None):
    return Line2D([], [], ls="none", marker=marker, ms=4, color=c, mfc=face or c), name


def d_hours():
    t = table("readings_hours")
    fig = F.figure(168.0, 47.0)
    norm, cmap = TwoSlopeNorm(0, -40, 80), plt.get_cmap("RdBu_r").with_extremes(bad="#DCDCDC")
    for k, g in enumerate(FOUR):
        q = t[t.group.eq(g)]
        z = q.assign(change=q.change.where(q.dates >= 7)).pivot(index="temperature", columns="hour", values="change")
        ax = F.axes_mm(fig, 12.5 + k * 35.0, 8.0, 32.5, 34.8)
        N.style_axis(ax)
        ax.set_facecolor("#E6E6E6")
        ax.pcolormesh(np.arange(0, 24.1, 0.5), np.r_[z.index, z.index[-1] + 2], np.ma.masked_invalid(z.to_numpy()), cmap=cmap, norm=norm, rasterized=True)
        ax.set(xlim=(0, 24), xticks=range(0, 25, 6), ylim=(-4, 26), yticks=range(0, 26, 5))
        title(ax, g[0] + g[1:].replace(", ", " "))
        if k:
            ax.set_yticklabels([])
        else:
            ax.set_ylabel("Daily mean temperature (°C)")
        ax.set_xlabel("Hour of the day")
    cb = fig.colorbar(ScalarMappable(norm=norm, cmap=cmap), cax=F.axes_mm(fig, 153.0, 8.0, 2.0, 34.8), ticks=[-40, -20, 0, 40, 80], extend="both", extendfrac=0.04)
    cb.set_label("Demand against 12 to 14 °C\n(% of mean demand)", fontsize=LABEL, labelpad=3.5, linespacing=1.05)
    cb.outline.set_linewidth(N.LW["axis"] * 0.8)
    cb.ax.minorticks_off()
    cb.ax.tick_params(labelsize=TICK, length=1.5, width=N.LW["tick"], pad=1.0)
    N.save(fig, "rep_d_hours")


def rows(ax, t, key, value, order, colours, labels):
    """Horizontal estimates with intervals; one row for each group and one colour for each value of key."""
    y = np.arange(len(order))
    for q, (k, c) in enumerate(colours):
        s = t[t[key].eq(k)].set_index("group").reindex([n for n, _ in order])
        yy = y + (q - (len(colours) - 1) / 2) * 0.32
        ax.hlines(yy, s.lo, s.hi, color=c, lw=LW, zorder=3)
        mark(ax, s[value], yy, (c, "o", True), ms=3.8)
    ax.set(ylim=(len(order) - 0.45, -0.55), yticks=y)
    ax.set_yticklabels([v for _, v in order] if labels else [])
    ax.tick_params(axis="y", length=0)


def d_contrasts():
    fig = F.figure(100.0, 46.0)
    ax = F.axes_mm(fig, 43.0, 8.0, 56.0, 34.0)
    N.style_axis(ax)
    ax.axvline(0, **N.REFERENCE_LINE)
    ax.axhline(2.5, color="#BBBBBB", lw=0.5, zorder=0)
    rows(ax, table("readings_contrasts"), "side", "change", ROWS, [("heat", HOT), ("cold", COLD)], True)
    ax.set(xlim=(-10, 56), xticks=[0, 20, 40], xlabel="Change in demand (% of mean demand)")
    inside(ax, [dot(HOT, "five hottest days"), dot(COLD, "five coldest days")], loc="lower right")
    title(ax, "Demand on the most extreme days")
    N.save(fig, "rep_d_contrasts")


def d_top():
    t = table("readings_top").query("demand == 'day mean'")
    fig = F.figure(64.0, 46.0)
    ax = F.axes_mm(fig, 3.0, 8.0, 59.0, 34.0)
    N.style_axis(ax)
    ax.axvline(10, **N.REFERENCE_LINE)
    ax.axhline(2.5, color="#BBBBBB", lw=0.5, zorder=0)
    rows(ax, t, "days", "share", ROWS, [("hottest 10% of days", HOT), ("coldest 10% of days", COLD)], False)
    ax.set(xlim=(0, 90), xticks=[0, 20, 40, 60, 80], xlabel="Share of the days with the highest demand (%)")
    inside(ax, [dot(HOT, "hottest 10%"), dot(COLD, "coldest 10%")])
    title(ax, "Weather on the days with the highest demand")
    N.save(fig, "rep_d_top")


def d_spells():
    t = table("readings_spells").query("part == 'day mean' and group == 'All sites'")
    fig = F.figure(76.0, 43.0)
    for k, (days, text, labels, xl) in enumerate(((["day 2", "day 3", "day 4 or later"], "During a spell", ["2", "3", "4 or\nlater"], "Day of the spell"), (["1 day after", "2 days after"], "After a spell", ["1", "2"], "Days after the spell"))):
        w = [32.0, 22.0][k]
        ax = F.axes_mm(fig, [13.0, 52.0][k], 11.0, w, 28.0)
        N.style_axis(ax)
        ax.axhline(0, **N.REFERENCE_LINE)
        for q, (side, c) in enumerate((("heat", HOT), ("cold", COLD))):
            s = t[t.side.eq(side)].set_index("day").reindex(days)
            x = np.arange(len(days)) + (q - 0.5) * 0.24
            ax.vlines(x, s.lo, s.hi, color=c, lw=LW, zorder=3)
            mark(ax, x, s.change, (c, "o", True), ms=3.8)
        ax.set(xlim=(-0.5, len(days) - 0.5), xticks=range(len(days)), ylim=(-7.5, 11), yticks=[-5, 0, 5, 10], xlabel=xl)
        ax.set_xticklabels(labels, linespacing=0.95)
        ax.tick_params(axis="x", length=0)
        title(ax, text)
        if k:
            ax.set_yticklabels([])
        else:
            ax.set_ylabel(CHANGE, linespacing=1.05)
            inside(ax, [dot(HOT, "heat"), dot(COLD, "cold")], loc="upper left", ncol=2, columnspacing=1.0)
    N.save(fig, "rep_d_spells")


def d_nights():
    t = table("readings_nights")
    t = t[t.measure.str.startswith("warm")]
    parts = [("same night (00-06)", "same\nnight"), ("following daytime (09-21)", "next\ndaytime")]
    fig = F.figure(42.0, 43.0)
    ax = F.axes_mm(fig, 12.0, 11.0, 29.0, 28.0)
    N.style_axis(ax)
    ax.axhline(0, **N.REFERENCE_LINE)
    for q, (g, st) in enumerate((("Acute, without CHP", (STYLE[G3[0]][0], STYLE[G3[0]][1], False)), ("Other inpatient", STYLE[G3[1]]), ("Other clinical", STYLE[G3[2]]))):
        s = t[t.group.eq(g)].set_index("part").reindex([p for p, _ in parts])
        x = np.arange(2) + (q - 1) * 0.24
        ax.vlines(x, s.lo, s.hi, color=st[0], lw=LW, zorder=3)
        mark(ax, x, s.change, st, ms=3.8)
    ax.set(xlim=(-0.5, 1.5), xticks=range(2), ylim=(-0.5, 7), yticks=[0, 2, 4, 6])
    ax.set_xticklabels([v for _, v in parts], linespacing=0.95)
    ax.tick_params(axis="x", length=0)
    ax.set_ylabel(CHANGE, linespacing=1.05)
    title(ax, "Warm nights, hot days")
    N.save(fig, "rep_d_nights")


def d_sun():
    t = table("readings_sun")
    fig = F.figure(46.0, 43.0)
    ax = F.axes_mm(fig, 13.0, 11.0, 32.0, 28.0)
    N.style_axis(ax)
    ax.axhline(0, **N.REFERENCE_LINE)
    cases = [("above 20 deg C", "summer,\n> 20 °C"), ("below 20 deg C", "summer,\n< 20 °C"), ("all days", "winter")]
    for q, (g, name) in enumerate((("Solar panels on site", "with solar panels"), ("No solar panels", "without"))):
        s = t[t.group.eq(g)].set_index("days").reindex([c for c, _ in cases])
        x = np.arange(3) + (q - 0.5) * 0.26
        ax.vlines(x, s.lo, s.hi, color=BLACK, lw=LW, zorder=3)
        mark(ax, x, s.change, (BLACK, "o", not q), ms=3.8)
    ax.set(xlim=(-0.5, 2.5), xticks=range(3), ylim=(-22, 4), yticks=[-20, -10, 0])
    ax.set_xticklabels([v for _, v in cases], linespacing=0.95)
    ax.tick_params(axis="x", length=0)
    ax.set_ylabel("Change for 100 W m$^{-2}$\n(% of mean demand)", linespacing=1.05)
    inside(ax, [dot(BLACK, "solar panels"), dot(BLACK, "no solar panels", face="white")], loc="lower left")
    title(ax, "Irradiance")
    N.save(fig, "rep_d_sun")


EVENTS = [("s2022", "summer\n2022"), ("s2026", "summer\n2026"), ("w2010", "winter\n2010 to 2011"), ("c2018", "Feb. to Mar.\n2018")]


def f_estate():
    """Change per hospital and in the sum of all hospitals on the same dates, six models."""
    t = pd.read_csv(HOME / "audit_20261228/common_dates.csv").query("selection == 'main'")
    fig = F.figure(82.0, 46.0)
    for k, (g, text) in enumerate((("all", "All 77 sites"), ("without_acute_CHP", "Without acute CHP"))):
        ax = F.axes_mm(fig, 13.0 + 35.0 * k, 15.5, 33.0, 26.5)
        N.style_axis(ax)
        ax.axhline(0, **N.REFERENCE_LINE)
        for q, (col, filled) in enumerate((("equal", False), ("weighted", True))):
            for i, (e, _) in enumerate(EVENTS):
                s = t[t.event.eq(e) & t.group.eq(g)].set_index("model")[col]
                x = i + (q - 0.5) * 0.34
                ax.vlines(x, s.min(), s.max(), color=BLUE, lw=0.6)
                ax.plot([x] * len(s), s, ls="none", marker="_", ms=4, mew=0.6, color=BLUE, alpha=0.6)
                mark(ax, [x], [s["large"]], (BLUE, "o", filled), ms=4.2)
        ax.set(xlim=(-0.5, 3.5), xticks=range(4), ylim=(-1, 24), yticks=[0, 10, 20])
        ax.set_xticklabels(["2022", "2026", "2010 to\n2011", "2018"], linespacing=0.95)
        ax.tick_params(axis="x", length=0)
        for at, season in ((0.5, "Summer"), (2.5, "Winter")):
            ax.text(at, -7.6, season, ha="center", va="top", fontsize=LABEL)
        title(ax, text)
        if k:
            ax.set_yticklabels([])
        else:
            ax.set_ylabel(CHANGE, linespacing=1.05)
    legend(fig, [dot(BLUE, "equal weights", face="white"), dot(BLUE, "demand weights"), (Line2D([], [], color=BLUE, lw=0.6), "six models")], ncol=3)
    N.save(fig, "rep_f_estate")


def f_often():
    """Share of days with high demand and mean excess on these days."""
    t = table("often_and_size").query("group == 'All sites'")
    cases = [("summer", "now", "summer 2025"), ("summer", "2022", "summer 2022"), ("summer", "2026", "summer 2026"), ("summer", "2026 in the 2040s", "2026 in the 2040s"), ("winter", "now", "winter 2025 to 2026"), ("winter", "2010 to 2011", "winter 2010 to 2011"), ("winter", "2010 to 2011 in the 2040s", "2010 to 2011 in the 2040s")]
    fig = F.figure(102.0, 46.0)
    for k, (col, text, label, lim, tick) in enumerate((("often", "How often", "Share of days (%)", (0, 18), [0, 5, 10, 15]), ("size", "By how much", "Excess (% of mean demand)", (0, 14.5), [0, 5, 10]))):
        ax = F.axes_mm(fig, [35.0, 69.5][k], 8.0, 32.0, 34.0)
        N.style_axis(ax)
        ax.axhline(3.5, color="#BBBBBB", lw=0.5, zorder=0)
        if not k:
            ax.axvline(5, **N.REFERENCE_LINE)
        for q, m in enumerate(("regression", "large")):
            _, c, _, marker, filled = MODELS[m]
            d = t[t.model.eq(m)].set_index(["season", "weather"])
            r = pd.DataFrame([d.loc[(s, w)] for s, w, _ in cases])
            y = np.arange(len(cases)) + (q - 0.5) * 0.34
            ax.hlines(y, r[f"{col}_lo"], r[f"{col}_hi"], color=c, lw=LW, zorder=3)
            mark(ax, r[col], y, (c, marker, filled), ms=3.6)
        ax.set(ylim=(6.55, -0.55), yticks=range(7), xlim=lim, xticks=tick, xlabel=label)
        ax.set_yticklabels([v for *_, v in cases] if not k else [])
        ax.tick_params(axis="y", length=0)
        title(ax, text)
    N.save(fig, "rep_f_often")


def f_spells():
    """Effect of the length of a spell, of warm nights and of irradiance, six models; readings where the same comparison exists."""
    t = table("spell_contrasts").query("group == 'All sites'")
    r = table("readings_spells").query("part == 'day mean' and group == 'All sites' and day == 'day 3'").set_index("side")
    n = table("readings_nights").query("group == 'All sites' and part == 'day mean'").iloc[1]
    cases = [("three days minus one, day 5", "third\nhot day", r.loc["heat"]), ("cold: three days minus one, day 5", "third\ncold day", r.loc["cold"]), ("warm minus cool nights, days 2-5", "warm\nnights", n), ("first day after five hot days", "day after\nheat", table("readings_spells").query("part == 'day mean' and group == 'All sites' and side == 'heat' and day == '1 day after'").iloc[0]), ("first day after five cold days", "day after\ncold", table("readings_spells").query("part == 'day mean' and group == 'All sites' and side == 'cold' and day == '1 day after'").iloc[0])]
    fig = F.figure(84.0, 46.0)
    ax = F.axes_mm(fig, 12.0, 11.5, 71.0, 30.5)
    N.style_axis(ax)
    ax.axhline(0, **N.REFERENCE_LINE)
    for i, (key, _, real) in enumerate(cases):
        ax.vlines(i - 0.36, real.lo, real.hi, color=BLACK, lw=LW)
        ax.plot(i - 0.36, real.change, marker="_", ms=6, mew=1.3, color=BLACK, ls="none")
        for q, m in enumerate(MODELS):
            s = t[t.contrast.eq(key) & t.model.eq(m)]
            if len(s):
                _, c, _, marker, filled = MODELS[m]
                x = i - 0.24 + q * 0.12
                ax.vlines(x, s.lo, s.hi, color=c, lw=LW, zorder=3)
                mark(ax, [x], s.change, (c, marker, filled), ms=3.4)
    ax.set(xlim=(-0.55, len(cases) - 0.45), xticks=range(len(cases)), ylim=(-7, 12), yticks=[-5, 0, 5, 10])
    ax.set_xticklabels([v for _, v, _ in cases], linespacing=0.95)
    ax.tick_params(axis="x", length=0)
    ax.set_ylabel(CHANGE, linespacing=1.05)
    title(ax, "Long spells and warm nights")
    N.save(fig, "rep_f_spells")


def f_tails():
    """Share of readings above the 90% and 99% quantile on usual, extreme and record days, days chosen with the forecast or with hindsight."""
    t = table("tail_quality").query("season == 'summer' and leads == '1-7'")
    cases = [("forecast", "usual", "usual"), ("forecast", "extreme", "hot"), ("forecast", "record", "beyond\nrange"), ("realised", "record", "beyond,\nrealised")]
    fig = F.figure(168.0, 43.0)
    for k, (name, nominal, text, lim, tick) in enumerate((("above_90", 10, "Readings above the 90% quantile", (0, 42), [0, 10, 20, 30, 40]), ("above_99", 1, "Readings above the 99% quantile", (0, 17.5), [0, 5, 10, 15]), ("tw", None, "Error for high demand", (0, 6.6), [0, 2, 4, 6]))):
        ax = F.axes_mm(fig, (12.0, 65.0, 122.0)[k], 9.5, (43.0, 43.0, 45.0)[k], 29.5)
        N.style_axis(ax)
        if nominal:
            ax.axhline(nominal, **N.REFERENCE_LINE)
        order = [m for m in MODELS if m in set(t.model)]
        for q, m in enumerate(order):
            _, c, _, marker, filled = MODELS[m]
            d = t[t.measure.eq(name) & t.model.eq(m)].set_index(["chosen_by", "days"])
            r = pd.DataFrame([d.loc[(h, s)] for h, s, _ in cases])
            x = np.arange(4) + (q - 2) * 0.15
            ax.vlines(x, r.lo, r.hi, color=c, lw=LW, zorder=3)
            mark(ax, x, r.value, (c, marker, filled), ms=3.4)
        ax.set(xlim=(-0.5, 3.5), xticks=range(4), ylim=lim, yticks=tick)
        ax.set_xticklabels([v for *_, v in cases], linespacing=0.95)
        ax.tick_params(axis="x", length=0)
        ax.set_ylabel("Share of readings (%)" if nominal else "Weighted CRPS\n(% of mean demand)", linespacing=1.05)
        title(ax, text)
    N.save(fig, "rep_f_tails")


def f_sources():
    t = table("uncertainty_sources")
    order = [("emission scenario, 2040s", "emissions, 2040s"), ("climate model, 2040s", "climate model, 2040s"), ("extreme season", "past extreme season"), ("forecasting model", "forecasting model"), ("hospital", "hospital")]
    fig = F.figure(64.0, 46.0)
    ax = F.axes_mm(fig, 27.5, 8.0, 35.0, 34.0)
    N.style_axis(ax)
    ax.axvline(0, **N.REFERENCE_LINE)
    for q, (side, c) in enumerate((("heat", HOT), ("cold", COLD))):
        s = t[t.side.eq(side) & t.model.isin(["large", "all"])].set_index("source").reindex([k for k, _ in order])
        y = np.arange(len(order)) + (q - 0.5) * 0.34
        ax.hlines(y, s.low, s.high, color=c, lw=2.2, alpha=0.45)
        mark(ax, s.centre, y, (c, "o", True), ms=3.6)
    ax.set(ylim=(len(order) - 0.45, -0.55), yticks=range(len(order)), xlim=(-6, 44), xticks=[0, 20, 40], xlabel="Change (% of mean demand)")
    ax.set_yticklabels([v for _, v in order])
    ax.tick_params(axis="y", length=0)
    inside(ax, [dot(HOT, "heat"), dot(COLD, "cold")])
    title(ax, "Range of the change")
    N.save(fig, "rep_f_sources")


SITES3 = [("Acute hospitals", "acute"), ("Other inpatient sites", "other\ninpatient"), ("Other clinical sites", "other\nclinical")]


def e_transfer():
    """Error for unseen trusts by the group used for training, against training on all sites."""
    t = table("group_transfer").query("what == 'against all'")
    rowsx = [("acute", "acute"), ("inpatient", "other inpatient"), ("clinical", "other clinical"), ("random11", "11 random sites"), ("random26", "26 random sites")]
    z = t.pivot(index="trained", columns="group", values="value").reindex([k for k, _ in rowsx])[[g for g, _ in SITES3]].to_numpy()
    fig = F.figure(65.0, 46.0)
    ax = F.axes_mm(fig, 21.0, 11.0, 26.5, 31.0)
    norm = TwoSlopeNorm(0, -1.8, 1.8)
    m = ax.imshow(z, cmap="RdBu_r", norm=norm, aspect="auto")
    ax.set(xticks=range(3), yticks=range(5), xlabel="Tested on")
    ax.set_xticklabels([v for _, v in SITES3], linespacing=0.95)
    ax.set_yticklabels([v for _, v in rowsx])
    ax.set_ylabel("Trained on", labelpad=1.5)
    ax.tick_params(length=0, labelsize=TICK)
    ax.set_xticks(np.arange(0.5, 2), minor=True), ax.set_yticks(np.arange(0.5, 4), minor=True)
    ax.grid(which="minor", color="white", lw=1.2)
    ax.tick_params(which="minor", length=0)
    for s in ax.spines.values():
        s.set_visible(False)
    title(ax, "Learning from one group")
    cb = fig.colorbar(m, cax=F.axes_mm(fig, 49.5, 11.0, 2.0, 31.0), ticks=[-1.5, -1, -0.5, 0, 0.5, 1, 1.5])
    cb.set_label("Difference in CRPS\n(% of mean demand)", fontsize=LABEL, labelpad=3.5, linespacing=1.05)
    cb.outline.set_linewidth(N.LW["axis"] * 0.8)
    cb.ax.minorticks_off()
    cb.ax.tick_params(labelsize=TICK, length=1.5, width=N.LW["tick"], pad=1.0)
    N.save(fig, "rep_e_transfer")


def e_teachers():
    t = table("group_transfer_check").query("against == 'all'")
    order = [("shape15", "similar profile"), ("eric15", "similar ERIC data"), ("near15", "nearest"), ("random15", "random"), ("far15", "different profile")]
    fig = F.figure(54.0, 46.0)
    ax = F.axes_mm(fig, 22.5, 11.0, 30.0, 31.0)
    N.style_axis(ax)
    ax.axvline(0, **N.REFERENCE_LINE)
    for q, (g, _) in enumerate(SITES3):
        s = t[t.group.eq(g)].set_index("trained").reindex([k for k, _ in order])
        y = np.arange(5) + (q - 1) * 0.24
        ax.hlines(y, s.lo, s.hi, color=STYLE[G3[q]][0], lw=LW, zorder=3)
        mark(ax, s.difference, y, STYLE[G3[q]], ms=3.6)
    ax.set(ylim=(4.5, -0.5), yticks=range(5), xlim=(-1.3, 6), xticks=[0, 2, 4, 6], xlabel="Difference in CRPS\n(% of mean demand)")
    ax.set_yticklabels([v for _, v in order])
    ax.tick_params(axis="y", length=0)
    title(ax, "Learning from 15 sites")
    N.save(fig, "rep_e_teachers")


def e_heat():
    """Change in demand on the hottest days of summer 2026 for acute hospitals and clinics by the training group."""
    t = table("group_transfer").query("what == 's2026'")
    order = [("acute", "acute"), ("inpatient", "other\ninpatient"), ("clinical", "other\nclinical"), ("all", "all sites")]
    fig = F.figure(48.0, 46.0)
    ax = F.axes_mm(fig, 12.0, 11.0, 35.0, 31.0)
    N.style_axis(ax)
    ax.axhline(0, **N.REFERENCE_LINE)
    for q, (g, _) in enumerate(SITES3):
        s = t[t.group.eq(g)].set_index("trained").reindex([k for k, _ in order])
        x = np.arange(4) + (q - 1) * 0.22
        ax.vlines(x, s.lo, s.hi, color=STYLE[G3[q]][0], lw=LW, zorder=3)
        mark(ax, x, s.value, STYLE[G3[q]], ms=3.6)
    ax.set(xlim=(-0.5, 3.5), xticks=range(4), ylim=(-0.8, 10), yticks=[0, 5, 10], xlabel="Trained on")
    ax.set_xticklabels([v for _, v in order], linespacing=0.95)
    ax.tick_params(axis="x", length=0)
    ax.set_ylabel(CHANGE, linespacing=1.05)
    title(ax, "Hottest days, 2026")
    N.save(fig, "rep_e_heat")


def e_neglect():
    """Ratio to comparable sites: severe backlog, spending on each pound of backlog, floor area without LED."""
    t = money("who").query("year == '2025_26'")
    order = [("built before 1965", "built before 1965"), ("built since 2000", "built since 2000"), ("PFI", "PFI"), ("leased", "leased"), ("London", "London"), ("North", "northern England"), ("most deprived fifth", "most deprived areas"), ("non-inpatient", "sites without inpatients")]
    fig = F.figure(104.0, 50.0)
    for k, (m, text) in enumerate((("severe backlog", "Severe backlog"), ("spending per pound of backlog", "Spending for each £ of backlog"), ("floor area without LED", "Floor area without LED"))):
        ax = F.axes_mm(fig, 28.5 + k * 25.6, 9.0, 23.0, 36.5)
        N.style_axis(ax)
        ax.axvline(1, **N.REFERENCE_LINE)
        s = t[t.measure.eq(m)].set_index("group").reindex([n for n, _ in order])
        y = np.arange(len(order))
        ax.hlines(y, s.lo, s.hi, color=BLACK, lw=LW, zorder=3)
        for yy, (_, r) in zip(y, s.iterrows()):
            mark(ax, [r.ratio], [yy], (BLACK, "o", str(r.both_years) == "True"), ms=3.8)
        ax.set_xscale("log")
        ax.minorticks_off()
        ax.set(ylim=(len(order) - 0.5, -0.5), yticks=y, xlim=(0.12, 5), xticks=[0.25, 0.5, 1, 2, 4], xlabel="Ratio" if k != 1 else "Ratio to comparable sites")
        ax.set_xticklabels(["¼", "½", "1", "2", "4"])
        ax.set_yticklabels([v for _, v in order] if not k else [])
        ax.tick_params(axis="y", length=0)
        ax.text(0, 1.03, ["Severe backlog", "Spending per £", "Floor without LED"][k], transform=ax.transAxes, fontsize=LABEL, va="bottom")
    N.save(fig, "rep_e_neglect")


def e_money():
    """Bill above that of comparable sites, in million pounds a year."""
    t = money("gaps")
    kinds = [("acute", "acute"), ("mental health", "mental health"), ("community", "community"), ("non-inpatient", "no inpatients")]
    fig = F.figure(62.0, 50.0)
    for k, (fuel, text) in enumerate((("elec", "Electricity"), ("gas", "Gas"))):
        ax = F.axes_mm(fig, 20.0 + 21.5 * k, 9.0, 19.5, 36.5)
        N.style_axis(ax)
        for i, (g, _) in enumerate(kinds):
            for q, (m, c) in enumerate((("use above best quarter", "#A9C6DE"), ("use above median", "#2B6CA3"))):
                r = t[t.fuel.eq(fuel) & t.measure.eq(m) & t.group.eq(g)].iloc[0]
                f = r.gbp_m / r.share
                ax.barh(i + (q - 0.5) * 0.36, r.gbp_m, height=0.34, color=c, lw=0, zorder=2)
                ax.hlines(i + (q - 0.5) * 0.36, r.lo * f, r.hi * f, color=BLACK, lw=0.6, zorder=3)
        ax.set(ylim=(3.6, -0.6), yticks=range(4), xlim=(0, 112), xticks=[0, 50, 100])
        ax.set_yticklabels([v for _, v in kinds] if not k else [])
        ax.tick_params(axis="y", length=0)
        title(ax, text)
        if k:
            inside(ax, [(Patch(fc="#A9C6DE"), "best quarter"), (Patch(fc="#2B6CA3"), "median")], loc="lower right")
        ax.set_xlabel("£ million a year")
    N.save(fig, "rep_e_money")


def e_backlog():
    """Sites in four groups by severe backlog per area: share of the backlog spent in the year and of sites without any spending."""
    t = money("neglect")
    fig = F.figure(54.0, 40.0)
    ax = F.axes_mm(fig, 11.0, 11.0, 42.0, 25.0)
    N.style_axis(ax)
    x = np.arange(4)
    ax.bar(x, t.spend_share, width=0.6, color="#2B6CA3", lw=0)
    ax.set(xlim=(-0.5, 3.5), xticks=x, ylim=(0, 16), yticks=[0, 5, 10, 15], xlabel="Quarter of the sites by severe backlog")
    ax.set_xticklabels(["lowest", "second", "third", "highest"])
    ax.tick_params(axis="x", length=0)
    ax.set_ylabel("Spending\n(% of the backlog)", linespacing=1.05)
    title(ax, "Spending on backlog, 2025 to 2026")
    N.save(fig, "rep_e_backlog")


def e_repeat():
    """Does well or uses much: share of sites by property, against the other sites."""
    t = money("well")
    order = [("South", "southern England"), ("leased", "leased"), ("built before 1965", "built before 1965"), ("PFI", "PFI"), ("CHP", "CHP"), ("solar panels", "solar panels"), ("heat pump", "heat pump"), ("LED above 80%", "mostly LED"), ("most deprived fifth", "most deprived areas")]
    fig = F.figure(110.0, 46.0)
    ax = F.axes_mm(fig, 28.0, 9.0, 80.0, 33.0)
    N.style_axis(ax)
    ax.axvline(0, **N.REFERENCE_LINE)
    for q, (w, name, c) in enumerate((("does well", "low use in both years", "#2B6CA3"), ("uses much", "high use in both years", GREY))):
        s = t[t.what.eq(w)].set_index("group").reindex([k for k, _ in order])
        y = np.arange(len(order)) + (q - 0.5) * 0.34
        ax.hlines(y, s.lo, s.hi, color=c, lw=LW, zorder=3)
        mark(ax, s.difference, y, (c, "o", True), ms=3.6)
    ax.set(ylim=(len(order) - 0.45, -0.55), yticks=range(len(order)), xlim=(-14, 19), xticks=[-10, 0, 10], xlabel="Difference in the share of sites (percentage points)")
    ax.set_yticklabels([v for _, v in order])
    ax.tick_params(axis="y", length=0)
    inside(ax, [dot("#2B6CA3", "low use in both years"), dot(GREY, "high use in both years")], loc="lower right")
    title(ax, "Energy use for the size and type of site")
    N.save(fig, "rep_e_repeat")


CLASS = {"summer": HOT, "winter": COLD}


def a_seasons():
    """Highest five-day mean of the temperature-driven demand in 240 seasons today and 240 seasons of 1950 to 1969."""
    from scipy.stats import gaussian_kde

    t = table("likelihood_seasons").query("group == 'All sites' and climate != 'measured'")
    names = [k for k in ("summer", "winter") if k in set(t.season)]
    fig = F.figure(82.0, 42.0)
    for k, season in enumerate(names):
        ax = F.axes_mm(fig, 6.0 + 39.0 * k, 9.0, 35.0, 29.0)
        N.style_axis(ax)
        q = t[t.season.eq(season)]
        x = np.linspace(q.five.min() - 3, q.five.max() + 3, 300)
        e = q[q.climate.eq("today")].five.quantile(0.9)
        for climate, c in (("past", GREY), ("today", CLASS[season])):
            y = gaussian_kde(q[q.climate.eq(climate)].five)(x)
            ax.fill_between(x, y, color=c, alpha=0.25, lw=0)
            ax.fill_between(x[x >= e], y[x >= e], color=c, alpha=0.8, lw=0)
            ax.plot(x, y, color=c, lw=LW)
        ax.set(yticks=[], ylim=(0, None), xlim=(x[0], x[-1]), xlabel="Highest five-day demand (%)")
        ax.spines["left"].set_visible(False)
        title(ax, "Summer" if season == "summer" else "Winter")
        inside(ax, [(Patch(fc=GREY, alpha=0.6), "1950 to 1969"), (Patch(fc=CLASS[season], alpha=0.8), "today")], handlelength=0.9)
    N.save(fig, "rep_a_seasons")


def a_days():
    """Share of days with high demand in 1950 to 1969, where 5% of days today are such days."""
    t = table("likelihood").query("measure == 'days'")
    order = [("All sites", "all sites"), ("Without acute CHP", "without acute CHP"), ("Acute", "acute"), ("Other inpatient", "other inpatient"), ("Other clinical", "other clinical")]
    names = [k for k in ("summer", "winter") if k in set(t.season)]
    fig = F.figure(84.0, 42.0)
    for k, season in enumerate(names):
        ax = F.axes_mm(fig, 25.5 + 29.5 * k, 9.0, 27.5, 29.0)
        N.style_axis(ax)
        ax.axvline(5, **N.REFERENCE_LINE)
        for q, (past, filled) in enumerate((("past", True), ("measured", False))):
            r = t[t.season.eq(season) & t.past.eq(past)].set_index("group").reindex([g for g, _ in order])
            y = np.arange(len(order)) + (q - 0.5) * 0.32
            ax.hlines(y, r.before_lo, r.before_hi, color=CLASS[season], lw=LW, zorder=3)
            mark(ax, r.before, y, (CLASS[season], "o", filled), ms=3.6)
        ax.set(ylim=(len(order) - 0.45, -0.55), yticks=range(len(order)), xlim=(0, 6.4) if season == "summer" else (0, None), xlabel="Share of days (%)")
        if season == "summer":
            ax.set_xticks([0, 2, 4, 6])
        ax.set_yticklabels([v for _, v in order] if not k else [])
        ax.tick_params(axis="y", length=0)
        title(ax, "Summer, 1950 to 1969" if season == "summer" else "Winter, 1950 to 1969")
    N.save(fig, "rep_a_days")


def a_models():
    """Demand on the most extreme days that comes from the warming since 1950 to 1969, six models and the readings."""
    t = table("attribution_forecast").query("days == 'extreme' and outcome == 'median'")
    cases = [("summer 2025, issued forecasts", "summer\n2025"), ("summer 2026 weather", "summer\n2026"), ("winter 2025 to 2026, issued forecasts", "winter\n2025 to 2026")]
    cases = [c for c in cases if c[0] in set(t.case)]
    fig = F.figure(110.0, 44.0)
    for k, (g, text) in enumerate((("All sites", "All sites, equal weights"), ("All sites, demand-weighted", "All sites, demand weights"))):
        ax = F.axes_mm(fig, 13.0 + 49.0 * k, 11.0, 47.0, 29.0)
        N.style_axis(ax)
        ax.axhline(0, **N.REFERENCE_LINE)
        for i, (c, _) in enumerate(cases):
            q = t[t.case.eq(c) & t.group.eq(g)].set_index("model")
            if "readings" in q.index:
                r = q.loc["readings"]
                ax.vlines(i - 0.38, r.lo, r.hi, color=BLACK, lw=LW)
                ax.plot(i - 0.38, r.change, marker="_", ms=6, mew=1.3, color=BLACK, ls="none")
            for j, m in enumerate(MODELS):
                if m in q.index:
                    _, colour, _, marker, filled = MODELS[m]
                    x = i - 0.25 + 0.12 * j
                    ax.vlines(x, q.lo[m], q.hi[m], color=colour, lw=LW, zorder=3)
                    mark(ax, [x], [q.change[m]], (colour, marker, filled), ms=3.6)
        ax.set(xlim=(-0.55, len(cases) - 0.45), xticks=range(len(cases)), ylim=(-6.5, 10.5), yticks=[-5, 0, 5, 10])
        ax.set_xticklabels([v for _, v in cases], linespacing=0.95)
        ax.tick_params(axis="x", length=0)
        title(ax, text)
        if k:
            ax.set_yticklabels([])
        else:
            ax.set_ylabel("Demand from warming\n(% of mean demand)", linespacing=1.05)
    N.save(fig, "rep_a_models")


def a_sites():
    """Distribution across sites of the demand from warming on the hottest days of summer 2026, by clinical group."""
    from scipy.stats import gaussian_kde

    with np.load(HOME / "private/attribution_sites.npz") as z:
        g = z["group"]
        k = next(f"{m}|summer 2026 weather" for m in ("large", "base", "regression") if f"{m}|summer 2026 weather" in z.files)
        v = z[k]
    fig = F.figure(55.0, 44.0)
    ax = F.axes_mm(fig, 2.0, 11.0, 51.0, 29.0)
    N.style_axis(ax)
    ax.axvline(0, **N.REFERENCE_LINE)
    rng = np.random.default_rng(1)
    for i, keep in enumerate((g < 2, g == 2, g == 3)):
        c, marker = STYLE[G3[i]][:2]
        q = v[keep & np.isfinite(v)]
        x = np.linspace(*np.nanpercentile(v, [0, 100]) + np.array([-2, 2]), 300)
        y = gaussian_kde(q)(x)
        ax.fill_between(x, i - 0.05 - 0.6 * y / y.max(), i - 0.05, color=c, alpha=0.3, lw=0)
        ax.plot(q, i + 0.13 + rng.uniform(-0.07, 0.07, len(q)), marker=marker, ms=2.6, mfc=c, mec="white", mew=0.3, ls="none", alpha=0.85)
    ax.set(ylim=(2.4, -0.75), yticks=[], xlabel="Demand from warming\n(% of mean demand)")
    ax.spines["left"].set_visible(False)
    title(ax, "Single sites, summer 2026")
    N.save(fig, "rep_a_sites")


def r_maps():
    """Smoothed percentile ranks of heat, building condition and vulnerable people around NHS sites, and sites with two or more high ranks."""
    from main_figure import MPath, PathPatch, england

    with np.load(HOME / "places/risk_maps.npz") as z:
        m = {k: z[k] for k in z.files}
    eng = england()
    x0, y0, x1, y1 = eng.total_bounds
    pad, w = 6000, 38.0
    h = w * (y1 - y0 + 2 * pad) / (x1 - x0 + 2 * pad)
    shape = MPath.make_compound_path(*[MPath(np.asarray(p.exterior.coords)[:, :2]) for p in getattr(eng.iloc[0], "geoms", [eng.iloc[0]])])
    X, Y = (np.r_[v - 2.5, v[-1] + 2.5] * 1000 for v in (m["x"], m["y"]))
    fig = F.figure(168.0, h + 16.5)
    kinds = [("heat", "Hot days", "YlOrRd", (15, 85)), ("building", "Old buildings, severe backlog", "Greys", (15, 85)), ("people", "Older people and bad health", "Purples", (15, 85)), ("two", "Two or three risks together", "BuPu", (0, 50))]
    for k, (name, text, cmap, lim) in enumerate(kinds):
        ax = F.axes_mm(fig, 1.0 + k * 42.5, 12.0, w, h)
        c = ax.pcolormesh(X, Y, np.ma.masked_invalid(m[name]), cmap=plt.get_cmap(cmap).with_extremes(bad="#E4E4E4"), vmin=lim[0], vmax=lim[1], rasterized=True)
        clip = PathPatch(shape, transform=ax.transData, fc="none", ec="none")
        ax.add_patch(clip)
        c.set_clip_path(clip)
        eng.boundary.plot(ax=ax, color="#1A1A1A", linewidth=0.35)
        ax.set(xlim=(x0 - pad, x1 + pad), ylim=(y0 - pad, y1 + pad), aspect="equal")
        ax.axis("off")
        ax.text(0.0, 1.01, text, transform=ax.transAxes, ha="left", va="bottom", fontsize=LABEL)
        cb = fig.colorbar(c, cax=F.axes_mm(fig, 5.0 + k * 42.5, 8.5, 30.0, 1.6), orientation="horizontal", ticks=[20, 50, 80] if k < 3 else [0, 25, 50], extend="both" if k < 3 else "max")
        cb.set_label("Mean rank of the sites" if k < 3 else "Share of the sites (%)", fontsize=LABEL, labelpad=1.0)
        cb.outline.set_linewidth(N.LW["axis"] * 0.8)
        cb.ax.minorticks_off()
        cb.ax.tick_params(labelsize=TICK, length=1.5, width=N.LW["tick"], pad=1.0)
    N.save(fig, "rep_r_maps")


def r_overlap():
    """Share of sites where high ranks come together, against chance; hot days or warm nights as the measure of heat."""
    t = pd.read_csv(HOME / "places/risk_sensitivity.csv")
    order = [("heat and building", "heat and buildings"), ("building and people", "buildings and people"), ("heat and people", "heat and people"), ("all three", "all three")]
    fig = F.figure(78.0, 42.0)
    ax = F.axes_mm(fig, 29.0, 9.0, 47.0, 29.0)
    N.style_axis(ax)
    for q, (v, c, filled) in enumerate((("main", HOT, True), ("warm nights", HOT, False))):
        s = t[t.version.eq(v)].set_index("overlap").reindex([k for k, _ in order])
        y = np.arange(4) + (q - 0.5) * 0.3
        ax.hlines(y, s.lo, s.hi, color=c, lw=LW, zorder=3)
        mark(ax, s.share, y, (c, "o", filled), ms=3.8)
    ax.vlines(s.chance, np.arange(4) - 0.38, np.arange(4) + 0.38, color=BLACK, lw=1.0)
    ax.set(ylim=(3.5, -0.5), yticks=range(4), xlim=(0, 23), xticks=[0, 5, 10, 15, 20], xlabel="Share of the sites (%)")
    ax.set_yticklabels([v for _, v in order])
    ax.tick_params(axis="y", length=0)
    inside(ax, [dot(HOT, "hot days"), dot(HOT, "warm nights", face="white"), (Line2D([], [], color=BLACK, lw=1.0, ls="none", marker="|", ms=7, mew=1.0), "expected by chance")], loc="lower right")
    title(ax, "Risks at the same site")
    N.save(fig, "rep_r_overlap")


def r_people():
    """Share of people whose nearest acute hospital is among the hottest third and among the third with the oldest buildings and most backlog."""
    t = pd.read_csv(HOME / "places/risk_people.csv").query("risk == 'both'").set_index("who")
    order = [("all people", "all people"), ("aged 75 or over", "aged 75 or over"), ("in bad health", "in bad health"), ("most deprived fifth", "most deprived fifth"), ("second most deprived", "second"), ("middle fifth", "third"), ("second least deprived", "fourth"), ("least deprived fifth", "least deprived fifth")]
    fig = F.figure(86.0, 42.0)
    ax = F.axes_mm(fig, 29.0, 9.0, 55.0, 29.0)
    N.style_axis(ax)
    s = t.reindex([k for k, _ in order])
    y = np.arange(len(order))
    ax.hlines(y, s.lo, s.hi, color=BLACK, lw=LW, zorder=3)
    mark(ax, s.share, y, (BLACK, "o", True), ms=3.8)
    ax.axhline(2.5, color="#BBBBBB", lw=0.5, zorder=0)
    ax.set(ylim=(len(order) - 0.45, -0.55), yticks=y, xlim=(0, 28), xticks=[0, 10, 20], xlabel="Share of people (%)")
    ax.set_yticklabels([v for _, v in order])
    ax.tick_params(axis="y", length=0)
    title(ax, "Nearest acute hospital: hot and in bad condition")
    N.save(fig, "rep_r_people")


def key(name, readings=False):
    fig = F.figure(168.0, 3.6)
    kw = dict(loc="center", frameon=False, borderpad=0, borderaxespad=0, fontsize=TICK, handletextpad=0.4, columnspacing=1.6, handlelength=1.4)
    items = [point(m) for m in MODELS] if readings else [(Line2D([], [], ls="none", marker=STYLE[g][1], ms=4, color=STYLE[g][0]), n) for g, n in zip(G3, ("acute", "other inpatient", "other clinical"))]
    if readings:
        items.append((Line2D([], [], ls="none", marker="_", ms=7, mew=1.3, color=BLACK), "meter readings"))
    fig.legend(*zip(*items), bbox_to_anchor=(0.5, 0.5), ncol=8, **kw)
    N.save(fig, f"rep_{name}")


PANELS = {k: v for k, v in globals().items() if k[:2] in ("d_", "f_", "e_", "a_", "r_") and callable(v)} | {"key_groups": lambda: key("key_groups"), "key_models": lambda: key("key_models", True)}

if __name__ == "__main__":
    for name in sys.argv[1:] or PANELS:
        PANELS[name]()
