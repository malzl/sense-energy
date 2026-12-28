"""Panels for the second part-three report: five weather variables, emission scenarios, joint forecasts and place.

    .venv/bin/python night.py [name ...]      reads the tables of code/scripts/hospital_extremes and hospital_hierarchy
Panels: events, variables, errors, emission, levels, inputs, shared, places, distribution, sums, clinical, extrapolation. A panel without data is named and skipped.
"""

import sys

from matplotlib.patches import Patch
from scipy.stats import norm

from panels import F, HOME, LABEL, LW, MODELS, N, TICK, Line2D, handle, legend, mark, np, pd

MODELS = {**{k: v for k, v in MODELS.items() if k != "relation"}}
G3 = ["Acute hospitals", "Other inpatient sites", "Other clinical sites"]
STYLE = {G3[0]: (N.GROUP3["acute"], "o", True), G3[1]: (N.GROUP3["other inpatient"], "s", True), G3[2]: (N.GROUP3["other clinical"], "^", True)}
SHORT = {G3[0]: "Acute", G3[1]: "Other\ninpatient", G3[2]: "Other\nclinical"}
CHANGE = "Change in demand\n(% of mean demand)"
VARIABLES = [("temp", "temperature"), ("sun", "irradiance"), ("humidity", "humidity"), ("wind", "wind"), ("rain", "precipitation")]
LEVELS = [("meter", "Meters"), ("site", "Sites"), ("trust", "Trusts"), ("region", "Regions"), ("total", "All sites")]


def table(name):
    f = HOME / f"{name}.csv"
    return pd.read_csv(f) if f.exists() else pd.DataFrame()


def title(ax, text):
    ax.text(0, 1.03, text, transform=ax.transAxes, fontsize=LABEL, va="bottom")


def dots(ax, t, keys, col, order, step=0.115, ms=3.6):
    """Estimate and 95% interval of every model at each key of column "col"."""
    for q, m in enumerate(order):
        _, colour, _, marker, filled = MODELS[m]
        s = t[t.model.eq(m)].drop_duplicates(col).set_index(col).reindex(keys)
        x = np.arange(len(keys)) + (q - (len(order) - 1) / 2) * step
        ax.vlines(x, s.lo, s.hi, color=colour, lw=LW, zorder=3)
        mark(ax, x, s.change, (colour, marker, filled), ms=ms)


def have(t):
    return [m for m in MODELS if m in set(t.model)]


def events():
    t = table("rich_changes").query("lead == 0 and issues == 'own' and days == 'extreme' and outcome == 'mean'")
    names = [("s2022", "Hottest days, summer 2022"), ("s2026", "Hottest days, summer 2026"), ("w2010", "Coldest days, winter 2010 to 2011"), ("c2018", "Coldest days, early spring 2018")]
    t = t[t.scenario.isin([n for n, _ in names]) & t.group.isin(G3)]
    order = have(t)
    lim = [min(0, t.lo.min()) - 1.5, t.hi.max() + 1.5]
    fig = F.figure(168.0, 92.0)
    for k, (event, text) in enumerate(names):
        ax = F.axes_mm(fig, 13.0 + (k % 2) * 80.0, 54.0 - (k // 2) * 42.0, 73.5, 31.0)
        N.style_axis(ax)
        ax.axhline(0, **N.REFERENCE_LINE)
        dots(ax, t[t.scenario.eq(event)], G3, "group", order, 0.12)
        ax.set(xlim=(-0.5, 2.5), xticks=range(3), ylim=lim)
        ax.set_xticklabels([SHORT[g].replace("\n", " ") for g in G3] if k > 1 else [])
        ax.tick_params(axis="x", length=0)
        title(ax, text)
        if k % 2 == 0:
            ax.set_ylabel(CHANGE, linespacing=1.05)
        else:
            ax.set_yticklabels([])
    legend(fig, [point(m) for m in order], ncol=6)
    N.save(fig, "night_events", data=t)


def variables():
    t = table("rich_changes").query("lead == 0 and issues == 'own' and days == 'extreme' and outcome == 'mean' and group == 'All sites'")
    t = t[t.scenario.str.contains("@")].assign(event=lambda d: d.scenario.str.partition("@")[0], field=lambda d: d.scenario.str.partition("@")[2])
    both = table("rich_changes").query("lead == 0 and issues == 'own' and days == 'extreme' and outcome == 'mean' and group == 'All sites'")
    t = pd.concat([t, both[both.scenario.isin(["s2026", "w2010"])].assign(event=lambda d: d.scenario, field="all")])
    keys = [k for k, _ in VARIABLES] + ["all"]
    order = have(t)
    t = t[t.model.isin(order)]
    fig = F.figure(168.0, 55.0)
    for k, (event, text) in enumerate([("s2026", "Hottest days, summer 2026"), ("w2010", "Coldest days, winter 2010 to 2011")]):
        ax = F.axes_mm(fig, 13.0 + k * 80.0, 15.0, 73.5, 34.0)
        N.style_axis(ax)
        ax.axhline(0, **N.REFERENCE_LINE)
        dots(ax, t[t.event.eq(event)], keys, "field", order, 0.13)
        ax.set(xlim=(-0.5, 5.5), xticks=range(6))
        ax.set_xticklabels([v for _, v in VARIABLES] + ["all five"], fontsize=TICK)
        ax.tick_params(axis="x", length=0)
        title(ax, text)
        if not k:
            ax.set_ylabel(CHANGE, linespacing=1.05)
    legend(fig, [point(m) for m in order], ncol=6)
    N.save(fig, "night_variables", data=t)


def errors():
    """Realised weather against weather with forecast errors: change in demand by lead day; CRPS difference in the test period."""
    t = table("rich_changes").query("issues == 'own' and days == 'extreme' and outcome == 'mean' and group == 'All sites' and lead > 0")
    e = table("rich_weather_errors").query("group == 'All sites' and lead > 0")
    order = [m for m in ("regression", "lightgbm", "large") if m in set(t[t.scenario.eq("s2026f")].model)]
    fig = F.figure(168.0, 55.0)
    for k, (names, text) in enumerate([(("s2026", "s2026f"), "Hottest days, summer 2026"), (("w2010", "w2010f"), "Coldest days, winter 2010 to 2011")]):
        ax = F.axes_mm(fig, 13.0 + k * 53.0, 17.0, 46.0, 34.0)
        N.style_axis(ax)
        ax.axhline(0, **N.REFERENCE_LINE)
        for m in order:
            _, colour, _, marker, filled = MODELS[m]
            for n, ls in zip(names, ("-", (0, (2, 1.4)))):
                s = t[t.scenario.eq(n) & t.model.eq(m)].sort_values("lead")
                ax.plot(s.lead, s.change, color=colour, lw=LW, ls=ls, zorder=3)
                mark(ax, s.lead, s.change, (colour, marker, filled), ms=2.8)
        ax.set(xlim=(0.6, 7.4), xticks=range(1, 8), xlabel="Days ahead")
        title(ax, text)
        if not k:
            ax.set_ylabel(CHANGE, linespacing=1.05)
    ax = F.axes_mm(fig, 125.0, 17.0, 42.0, 34.0)
    N.style_axis(ax)
    ax.axhline(0, **N.REFERENCE_LINE)
    o = have(e)  # every model with scored runs
    for q, m in enumerate(o):
        _, colour, _, marker, filled = MODELS[m]
        s = e[e.model.eq(m)].sort_values("lead")
        x = s.lead + (q - (len(o) - 1) / 2) * 0.1
        ax.vlines(x, s.lo, s.hi, color=colour, lw=0.6)
        ax.plot(x, s.difference, color=colour, lw=LW, zorder=3)
        mark(ax, x, s.difference, (colour, marker, filled), ms=2.8)
    ax.set(xlim=(0.6, 7.4), xticks=range(1, 8), xlabel="Days ahead")
    ax.set_ylabel("Change in CRPS\n(% of mean demand)", linespacing=1.05)
    title(ax, "Realised weather, test period")
    items = [point(m) for m in dict.fromkeys([*order, *o])]
    items += [(Line2D([], [], color="#555555", lw=LW), "realised weather"), (Line2D([], [], color="#555555", lw=LW, ls=(0, (2, 1.4))), "with forecast errors")]
    legend(fig, items, ncol=len(items) if len(items) < 7 else 4)
    N.save(fig, "night_errors", data=t)


def point(m):
    """Legend entry of a model in charts without lines."""
    _, colour, _, marker, filled = MODELS[m]
    return Line2D([], [], ls="none", marker=marker, ms=4, color=colour, mfc=colour if filled else "white"), handle(m)[1]


def emission(model=None):
    t = table("emission_scenarios")
    model = model or next(m for m in ("large", "regression") if m in set(t.model))
    print("night_emission shows", model)
    t = t.query(f"model == '{model}' and outcome == 'mean' and scenario != 'SSP1-1.9' and period != '2021-2040'")
    t = t[t.group.isin(G3)]
    assert len(t), f"no emission scenarios for {model}"
    ssp = ["SSP1-2.6", "SSP2-4.5", "SSP3-7.0", "SSP5-8.5"]
    fig = F.figure(168.0, 88.0)
    panels = [("summer", "all", "Summer"), ("summer", "extreme", "Hottest days"), ("winter", "extreme", "Coldest days"), ("year", "all", "Full year")]
    for k, (season, days, text) in enumerate(panels):
        s = t[t.season.eq(season) & t.days.eq(days)]
        lim = (min(-1, s[["change_low_warming", "change_high_warming"]].min().min() * 1.1), max(1, s[["change_low_warming", "change_high_warming"]].max().max() * 1.08))
        for j, period in enumerate(["2041-2060", "2081-2100"]):
            ax = F.axes_mm(fig, 19.0 + k * 38.0, 51.0 - j * 38.0, 32.0, 29.0)
            N.style_axis(ax)
            ax.axhline(0, **N.REFERENCE_LINE)
            for i, g in enumerate(G3):
                q = s[s.period.eq(period) & s.group.eq(g)].set_index("scenario").reindex(ssp)
                colour, marker, filled = STYLE[g]
                x = np.arange(4) + (i - 1) * 0.2
                ax.vlines(x, q.change_low_warming, q.change_high_warming, color=colour, lw=LW)
                mark(ax, x, q.change, (colour, marker, filled), ms=3.6)
            ax.set(xlim=(-0.5, 3.5), xticks=range(4), ylim=lim)
            ax.set_xticklabels([v.replace("SSP", "").replace("-", "–") for v in ssp] if j else [])
            if not j:
                title(ax, text)
            if not k:
                ax.set_ylabel(f"{period.replace('-', ' to ')}\n{CHANGE}", linespacing=1.05)
            if k == 1 and j:
                ax.set_xlabel("Emission scenario (SSP)", labelpad=1.5)
    items = [(Line2D([], [], ls="none", marker=STYLE[g][1], ms=4, color=STYLE[g][0]), SHORT[g].replace("\n", " ").lower()) for g in G3]
    legend(fig, items, ncol=3)
    N.save(fig, "night_emission", data=t)


def levels(inputs="temperature"):
    """Gain of the joint forecast by level, all models; CRPS by level."""
    t = table("hierarchy/levels").query("lead == 0")
    t = t[t.inputs.eq(inputs)]
    order = have(t)
    fig = F.figure(168.0, 52.0)
    ax = F.axes_mm(fig, 13.0, 11.5, 46.0, 34.0)
    N.style_axis(ax)
    d = t[t.method.eq("direct")].assign(change=lambda x: x.crps, lo=np.nan, hi=np.nan)
    dots(ax, d, [k for k, _ in LEVELS], "level", order, 0.13)
    ax.set(ylim=(0, 1.08 * d.crps.max()))
    ax.set_ylabel("CRPS\n(% of mean demand)", linespacing=1.05)
    title(ax, "Separate forecast for each level")
    axes = [ax]
    for k, (method, text) in enumerate([("bottom", "Sum of the meter forecasts"), ("mint", "Forecasts of all levels combined")]):
        ax = F.axes_mm(fig, 72.0 + k * 49.5, 11.5, 46.0, 34.0)
        N.style_axis(ax)
        ax.axhline(0, **N.REFERENCE_LINE)
        dots(ax, t[t.method.eq(method)], [k for k, _ in LEVELS], "level", order, 0.13)
        title(ax, text)
        axes.append(ax)
    lim = [min(a.get_ylim()[0] for a in axes[1:]), max(a.get_ylim()[1] for a in axes[1:])]
    axes[1].set(ylim=lim)
    axes[2].set(ylim=lim, yticklabels=[])
    axes[1].set_ylabel("Change in CRPS (%)")
    for ax in axes:
        ax.set(xlim=(-0.5, 4.5), xticks=range(5))
        ax.set_xticklabels([v for _, v in LEVELS])
        ax.tick_params(axis="x", length=0)
    legend(fig, [point(m) for m in order], ncol=6)
    N.save(fig, "night_levels", data=t)


def inputs():
    """Value of the calendar and of the temperature forecast by level."""
    t = table("hierarchy/input_value").query("lead == 0 and method == 'bottom'")
    t = t[t.input.isin(["calendar", "temperature"])]
    order = have(t)
    names = [("calendar", "Calendar"), ("temperature", "Temperature forecast")]
    names = [n for n in names if n[0] in set(t.input)]
    fig = F.figure(168.0, 50.0)
    w = (155.0 - 5.0 * (len(names) - 1)) / len(names)
    lim = (t.lo.min() * 1.05, max(t.hi.max() * 1.1, 1))
    for k, (what, text) in enumerate(names):
        ax = F.axes_mm(fig, 13.0 + k * (w + 5.0), 11.0, w, 33.0)
        N.style_axis(ax)
        ax.axhline(0, **N.REFERENCE_LINE)
        o = [m for m in order if m in set(t[t.input.eq(what)].model)]
        dots(ax, t[t.input.eq(what)], [k for k, _ in LEVELS], "level", o, 0.13)
        ax.set(xlim=(-0.5, 4.5), xticks=range(5), ylim=lim)
        ax.set_xticklabels([v for _, v in LEVELS])
        ax.tick_params(axis="x", length=0)
        title(ax, text)
        if k:
            ax.set_yticklabels([])
        else:
            ax.set_ylabel("Change in CRPS (%)")
    legend(fig, [point(m) for m in order], ncol=6)
    N.save(fig, "night_inputs", data=t)


def shared():
    """Share of the errors that is left at each level; correlation of forecast errors by kind of pair and by distance."""
    t, d, v = table("hierarchy/shared_errors"), table("hierarchy/shared_distance"), table("hierarchy/cancellation").query("method == 'direct' and inputs == 'temperature'")
    order = [m for m in MODELS if f"{m}_temperature" in set(t.run)]
    fig = F.figure(168.0, 52.0)
    ax = F.axes_mm(fig, 13.0, 11.5, 46.0, 34.0)
    N.style_axis(ax)
    keys = [k for k, _ in LEVELS]
    dots(ax, v.assign(change=v.left), keys, "level", order, 0.13)
    s = v[v.model.eq(order[-1])].set_index("level").reindex(keys)
    ax.hlines(s.independent, np.arange(5) - 0.4, np.arange(5) + 0.4, color="#000000", lw=0.8, zorder=2)
    ax.set(xlim=(-0.5, 4.5), xticks=range(5), ylim=(0, 105))
    ax.set_xticklabels([k for _, k in LEVELS])
    ax.tick_params(axis="x", length=0)
    ax.set_ylabel("Remaining error\n(% of the errors of all meters)", linespacing=1.05)
    title(ax, "Error left after adding up")
    kinds = ["same trust", "same region, other trust", "same clinical group, other region", "other"]
    s = t[t.run.str.endswith("_temperature") & t.part.eq("level") & t.pairs.isin(kinds)]
    s = s.assign(model=s.run.str.partition("_")[0], change=s.correlation)
    ax = F.axes_mm(fig, 73.0, 11.5, 42.0, 34.0)
    N.style_axis(ax)
    ax.axhline(0, **N.REFERENCE_LINE)
    dots(ax, s, kinds, "pairs", order, 0.13)
    top = 1.1 * max(s.hi.max(), d[d.part.eq("level")].hi.max())
    ax.set(xlim=(-0.5, 3.5), xticks=range(4), ylim=(-0.1 * top, top))
    ax.set_xticklabels(["same\ntrust", "same\nregion", "same\ngroup", "other"], linespacing=1.0)
    ax.tick_params(axis="x", length=0)
    title(ax, "Pairs of sites")
    ax.set_ylabel("Correlation of the errors", linespacing=1.05)
    ax = F.axes_mm(fig, 121.0, 11.5, 46.0, 34.0)
    N.style_axis(ax)
    ax.axhline(0, **N.REFERENCE_LINE)
    for q, m in enumerate(order):
        _, colour, ls, marker, filled = MODELS[m]
        s = d[d.run.eq(f"{m}_temperature") & d.part.eq("level")]
        x = np.arange(len(s)) + (q - (len(order) - 1) / 2) * 0.08
        ax.vlines(x, s.lo, s.hi, color=colour, lw=0.6)
        ax.plot(x, s.correlation, color=colour, lw=LW, ls=ls)
        mark(ax, x, s.correlation, (colour, marker, filled), ms=2.8)
    ax.set(xlim=(-0.5, 4.5), xticks=range(5), ylim=(-0.1 * top, top), xlabel="Distance between the sites (km)", yticklabels=[])
    ax.set_xticklabels(["<25", "25–75", "75–150", "150–250", ">250"])
    title(ax, "Pairs of sites in different trusts")
    items = [handle(m) for m in order] + [(Line2D([], [], color="#000000", lw=0.8), "if sites missed independently")]
    legend(fig, items, ncol=6)
    N.save(fig, "night_shared", data=t)


def places(models=("large", "base", "chronos2", "timexer", "lightgbm")):
    """Contrasts of place and type of site for the changes in extreme weather and for the joint forecasts."""
    t = table("place_contrasts")
    rows = [("s2026|summer|extreme", "Hottest days, summer 2026"), ("w2010|winter|extreme", "Coldest days, winter 2010 to 2011")]
    c = [("north", "north – south"), ("london", "London – rest"), ("rural", "rural – urban"), ("acute", "acute – other"), ("inpatient", "inpatient – clinical"), ("chp", "CHP – no CHP")]
    fig = F.figure(168.0, 62.0)
    sets = [(lambda m, k=k: f"change|{m}|{k}", v, "Difference in change\n(% of mean demand)") for k, v in rows] + [(lambda m: f"joint change|{m}|temperature", "Joint forecast, change in CRPS", "Difference (points)")]
    order = [m for m in MODELS if m in models]
    for k, (name, text, label) in enumerate(sets):
        ax = F.axes_mm(fig, 27.0 + k * 47.5, 17.0, 44.0, 39.0)
        N.style_axis(ax)
        ax.axvline(0, **N.REFERENCE_LINE)
        for q, m in enumerate(order):
            _, colour, _, marker, filled = MODELS[m]
            s = t[t.outcome.eq(name(m))].set_index("contrast").reindex([v for v, _ in c])
            y = np.arange(len(c)) + (q - (len(order) - 1) / 2) * 0.14
            ax.hlines(y, s.lo, s.hi, color=colour, lw=LW)
            mark(ax, s.difference, y, (colour, marker, filled), ms=3.2)
        ax.set(ylim=(5.5, -0.5), yticks=range(6), xlabel=label)
        ax.set_yticklabels([v for _, v in c] if not k else [])
        ax.tick_params(axis="y", length=0)
        title(ax, text)
    legend(fig, [point(m) for m in order], ncol=6)
    N.save(fig, "night_places", data=t)


def score(p):
    """Distance of a probability level on the axis (normal scores, as on probability paper)."""
    return norm.ppf(np.asarray(p, float))


PAPER = [0.01, 0.1, 0.5, 0.9, 0.99, 0.999]


def distribution(model=None):
    """Full distribution of Chronos-3: change of every quantile of the daily peak, change of the range, check with readings."""
    t = table("distribution_shift").query("outcome == 'peak' and days == 'extreme' and level >= 0.01")
    model = model or next(m for m in ("large", "base") if m in set(t.model))
    print("night_distribution shows", model)
    t = t[t.model.eq(model)]
    fig = F.figure(168.0, 100.0)
    top = 1.05 * t[t.scenario.isin(["s2026", "w2010"]) & t.group.isin(G3)][["change", "hi"]].max().max()
    for k, (event, text) in enumerate([("s2026", "Hottest days, summer 2026"), ("w2010", "Coldest days, winter 2010 to 2011")]):
        ax = F.axes_mm(fig, 13.0 + k * 80.0, 63.0, 73.5, 31.0)
        N.style_axis(ax)
        ax.axhline(0, **N.REFERENCE_LINE)
        for g in G3:
            s = t[t.scenario.eq(event) & t.group.eq(g)].sort_values("level")
            colour, marker, filled = STYLE[g]
            x = score(s.level)
            if s.lo.notna().all():
                ax.fill_between(x, s.lo, s.hi, color=colour, alpha=0.15, lw=0)
            ax.plot(x, s.change, color=colour, lw=LW, zorder=3)
            q = s[s.level.round(4).isin(PAPER)]
            mark(ax, score(q.level), q.change, (colour, marker, filled), ms=3.4)
        ax.set(xlim=score([0.008, 0.9993]), xticks=score(PAPER), ylim=(-0.03 * top, top), xlabel="Quantile of the daily peak (%)")
        ax.set_xticklabels([f"{100 * p:g}" for p in PAPER])
        title(ax, text)
        if k:
            ax.set_yticklabels([])
        else:
            ax.set_ylabel("Change in daily peak\n(% of mean demand)", linespacing=1.05)
    h = table("distribution_half").query("level != level and group == 'All sites'")
    order = [m for m in MODELS if m in set(h.model)]
    ax = F.axes_mm(fig, 13.0, 16.0, 67.0, 31.0)
    N.style_axis(ax)
    ax.axhline(0, **N.REFERENCE_LINE)
    events = [("s2022", "Summer\n2022"), ("s2026", "Summer\n2026"), ("w2010", "Winter\n2010 to 2011"), ("c2018", "Early spring\n2018")]
    dots(ax, h, [k for k, _ in events], "scenario", order, 0.12)
    ax.set(xlim=(-0.5, 3.5), xticks=range(4))
    ax.set_xticklabels([v for _, v in events], linespacing=1.0)
    ax.tick_params(axis="x", length=0)
    ax.set_ylabel("Change in the width of\nthe 80% range (%)", linespacing=1.05)
    title(ax, "Hottest or coldest days, all models")
    c = table("distribution_tails").query("outcome == 'half-hour' and days == 'hot' and level >= 0.01")
    ax = F.axes_mm(fig, 99.5, 16.0, 67.0, 31.0)
    N.style_axis(ax)
    ax.plot(score([0.005, 0.9995]), score([0.005, 0.9995]), color="#000000", lw=0.8, zorder=2)
    for m in [m for m in MODELS if m in set(c.model)]:
        _, colour, ls, marker, filled = MODELS[m]
        s = c[c.model.eq(m)].sort_values("level")
        ax.plot(score(s.level), score(s.below / 100), color=colour, lw=LW, zorder=3)
        q = s[s.level.round(4).isin(PAPER)]
        mark(ax, score(q.level), score(q.below / 100), (colour, marker, filled), ms=3.2)
    ax.set(xlim=score([0.008, 0.9993]), ylim=score([0.006, 0.9995]), xticks=score(PAPER), yticks=score(PAPER), xlabel="Quantile of the forecast (%)")
    ax.set_xticklabels([f"{100 * p:g}" for p in PAPER])
    ax.set_yticklabels([f"{100 * p:g}" for p in PAPER])
    ax.set_ylabel("Readings below\nthe quantile (%)", linespacing=1.05)
    title(ax, "Days hotter than the training data")
    groups = [(Line2D([], [], color=STYLE[g][0], lw=LW, marker=STYLE[g][1], ms=3.6), SHORT[g].replace("\n", " ").lower()) for g in G3]
    a = fig.legend(*zip(*groups), loc="lower center", bbox_to_anchor=(0.5, 51.0 / 100.0), ncol=3, frameon=False, fontsize=TICK, handlelength=1.6, columnspacing=1.6, borderaxespad=0)
    fig.add_artist(a)
    legend(fig, [point(m) for m in order] + [(Line2D([], [], color="#000000", lw=0.8), "correct quantiles")], ncol=7)
    N.save(fig, "night_distribution", data=t)


def sums():
    """Ways to add the full distributions of the meters: reserve above the median, and share of the readings above the 90% quantile."""
    t = table("hierarchy/sum_quantiles")
    keys = [("trust", "Trusts"), ("region", "Regions"), ("total", "All sites")]
    ways = {"same level": ("#7F7F7F", "s", True), "independent": ("#9ECAE1", "o", True), "correlated": ("#08519C", "o", True), "direct": ("#000000", "D", False)}
    names = {"same level": "same quantiles added", "independent": "independent draws", "correlated": "correlated draws", "direct": "separate forecast of the sum"}
    fig = F.figure(168.0, 52.0)
    sets = [("median_to_99", "Reserve (% of mean demand)", "From the median to the 99% quantile", None), ("below_90", "Readings above\nthe 90% quantile (%)", "Check with readings", 10)]
    for k, (what, label, text, line) in enumerate(sets):
        ax = F.axes_mm(fig, 13.0 + k * 86.5, 13.0, 67.0, 32.0)
        N.style_axis(ax)
        s = t[t.score.eq(what)]
        if line:
            s = s.assign(value=100 - s.value, lo=100 - s.hi, hi=100 - s.lo)
            ax.axhline(line, color="#000000", lw=0.8, zorder=1)
        for i, (way, style) in enumerate(ways.items()):
            q = s[s.method.eq(way)].set_index("level").reindex([v for v, _ in keys])
            x = np.arange(3) + (i - 1.5) * 0.16
            ax.vlines(x, q.lo, q.hi, color=style[0], lw=LW, zorder=3)
            mark(ax, x, q.value, style, ms=3.8)
        ax.set(xlim=(-0.5, 2.5), xticks=range(3))
        ax.set_ylim(0)
        ax.set_xticklabels([v for _, v in keys])
        ax.tick_params(axis="x", length=0)
        ax.set_ylabel(label, linespacing=1.05)
        title(ax, text)
    items = [(Line2D([], [], ls="none", marker=v[1], ms=4, color=v[0], mfc=v[0] if v[2] else "white"), names[k]) for k, v in ways.items()]
    legend(fig, items, ncol=4)
    N.save(fig, "night_sums", data=t)


def clinical():
    """Other clinical sites: measured reaction to cold and change of the 99% quantile, by site, by time of day and by quantile."""
    t = pd.read_parquet(HOME / "private/clinical_sites.parquet")
    kinds = {"other clinical, strong": ("#000000", "^", True), "other clinical, weak": ("#000000", "^", False)}
    fig = F.figure(168.0, 58.0)
    ax = F.axes_mm(fig, 14.0, 17.0, 41.0, 35.0)
    N.style_axis(ax)
    ax.axhline(0, **N.REFERENCE_LINE)
    for g, name in ((1, G3[1]), (0, G3[0]), (2, G3[2])):
        q = t[t.group.eq(g)]
        colour, marker, _ = STYLE[name]
        for strong in (False, True):
            z = q[q.kind.str.endswith("strong") == strong] if g == 2 else q[: 0 if strong else None]
            if len(z):
                mark(ax, z.early, z.w2010_99, (colour, marker, strong or g < 2), ms=3.0)
    ax.set(xlabel="Measured increase for each \u00b0C colder\n(% of mean demand)")
    ax.set_ylabel("Change in the 99% quantile of\nthe daily peak (% of mean demand)", linespacing=1.05)
    title(ax, "Each site, winter 2010 to 2011")
    d = table("clinical_heating_day")
    ax = F.axes_mm(fig, 69.0, 17.0, 40.0, 35.0)
    N.style_axis(ax)
    ax.axhline(0, **N.REFERENCE_LINE)
    for k, (colour, marker, filled) in kinds.items():
        s = d[d.kind.eq(k)].sort_values("hour")
        ax.fill_between(s.hour, s.lo, s.hi, color=colour, alpha=0.12, lw=0)
        ax.plot(s.hour, s.rise, color=colour, lw=LW)
        q = s[s.hour % 3 == 0]
        mark(ax, q.hour, q.rise, (colour, marker, filled), ms=3.2)
    ax.set(xlim=(-0.5, 24), xticks=range(0, 25, 6), xlabel="Hour of the day")
    ax.set_ylabel("Measured increase for each \u00b0C\ncolder (% of mean demand)", linespacing=1.05)
    title(ax, "Time of day, test period")
    c = table("clinical_heating_quantiles").query("scenario == 'w2010' and level >= 0.01")
    ax = F.axes_mm(fig, 123.0, 17.0, 41.0, 35.0)
    N.style_axis(ax)
    ax.axhline(0, **N.REFERENCE_LINE)
    lines = {"acute": STYLE[G3[0]], "other inpatient, weak": STYLE[G3[1]], **kinds}
    for k, (colour, marker, filled) in lines.items():
        s = c[c.kind.eq(k)].sort_values("level")
        ax.plot(score(s.level), s.change, color=colour, lw=LW)
        q = s[s.level.round(4).isin(PAPER)]
        mark(ax, score(q.level), q.change, (colour, marker, filled), ms=3.2)
        if k == "other clinical, strong":
            ax.fill_between(score(s.level), s.lo, s.hi, color=colour, alpha=0.12, lw=0)
    ax.set(xlim=score([0.008, 0.9993]), xticks=score(PAPER), xlabel="Quantile of the daily peak (%)")
    ax.set_xticklabels([f"{100 * p:g}" for p in PAPER], fontsize=TICK)
    ax.set_ylabel("Change in daily peak\n(% of mean demand)", linespacing=1.05)
    title(ax, "Coldest days, winter 2010 to 2011")
    names = ["acute", "other inpatient", "other clinical, strong reaction to cold", "other clinical, weak reaction to cold"]
    legend(fig, [(Line2D([], [], ls="none", marker=m, ms=4, color=c, mfc=c if f else "white"), n) for n, (c, m, f) in zip(names, lines.values())], ncol=4)
    N.save(fig, "night_clinical", data=c)


def extrapolation():
    """Curve of each model inside and beyond the temperatures of the estimation period, with the readings."""
    t = table("extrapolation").query("outcome == 'median' and beyond == beyond")
    fig = F.figure(168.0, 62.0)
    order = have(t.assign(model=t.source))
    for k, (side, text, label) in enumerate([("heat", "Heat, June to August", "\u00b0C above the hottest day in the training data"), ("cold", "Cold, November to March", "\u00b0C below the coldest day in the training data")]):
        ax = F.axes_mm(fig, 14.0 + k * 82.0, 19.0, 71.0, 37.0)
        N.style_axis(ax)
        s = t[t.side.eq(side)]
        end = 8 if side == "heat" else 4
        ax.axvspan(0, end + 0.8, color="#EEEEEE", lw=0, zorder=0)
        ax.axhline(0, **N.REFERENCE_LINE)
        r = s[s.source.eq("readings, all years") & s.change.notna()].sort_values("beyond")
        ax.fill_between(r.beyond, r.lo, r.hi, color="#000000", alpha=0.12, lw=0)
        ax.plot(r.beyond, r.change, color="#000000", lw=1.2, zorder=4)
        for i, m in enumerate(order):
            _, colour, _, marker, filled = MODELS[m]
            q = s[s.source.eq(m) & s.change.notna() & (s.beyond <= end)].sort_values("beyond")
            x = q.beyond + (i - (len(order) - 1) / 2) * 0.14
            ax.vlines(x, q.lo, q.hi, color=colour, lw=0.6)
            ax.plot(x, q.change, color=colour, lw=LW, zorder=3)
            mark(ax, x, q.change, (colour, marker, filled), ms=3.0)
        ax.set(xlim=(-12.8, end + 0.8), xticks=range(-12, end + 1, 4), xlabel=label)
        title(ax, text)
        if not k:
            ax.set_ylabel("Change in demand\n(% of mean demand)", linespacing=1.05)
    items = [point(m) for m in order] + [(Line2D([], [], color="#000000", lw=1.2), "readings"), (Patch(color="#EEEEEE"), "outside the training data")]
    legend(fig, items, ncol=4)
    N.save(fig, "night_extrapolation", data=t)


PANELS = dict(events=events, variables=variables, errors=errors, emission=emission, levels=levels, inputs=inputs, shared=shared, places=places, distribution=distribution, sums=sums, clinical=clinical, extrapolation=extrapolation)

if __name__ == "__main__":
    for name in sys.argv[1:] or PANELS:
        try:
            PANELS[name]()
        except (KeyError, ValueError, IndexError, AttributeError, pd.errors.UndefinedVariableError) as e:
            print(name, "skipped:", type(e).__name__, str(e)[:160])
