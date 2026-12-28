"""Figure 7b-d: visits and demand in the same weather, and where earlier visits improved forecasts.

Brief: ``../visits_brief.md`` (22 December 2026). Panel a stays ``revision/figures/fig3c_visits.pdf``.

    python fig_visits.py            all panels and keys into out/
    python fig_visits.py --scatter  also the scatter version of c into private/ (never exported)

b  matched_contrasts.csv    boxes: middle half of sites, line: median (as in Fig. 8b). Not intervals.
c  private sites.csv        one symbol per site, counted by month of improvement. Only counts leave the
                            private folder, no site scores. A scatter hides 20 of 30 Chronos-3 Large
                            sites within 0.1 points of zero.
d  condition_contrasts.csv  fill: other forecasts (open), subzero forecast (full), counts a week older (half).
"""

import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))

import _current_fig45 as M  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.markers import MarkerStyle  # noqa: E402
from matplotlib.patches import Patch, Rectangle  # noqa: E402

F, N, np, pd = M.F, M.N, M.np, M.pd
PROFILES = HERE.parents[2]
VISITATION = PROFILES / "visitation"
SITES = PROFILES / "rolling/private/visit_score_audit/sites.csv"
LABEL, TICK = N.FONT["label"], N.FONT["tick"]
CREDIT = (
    "This product contains data provided by The Oxford Partnership. Other than providing certain "
    "data sets, The Oxford Partnership has not been involved in the development of this product "
    "and accepts no responsibility whatsoever for the accuracy, completeness or reliability of "
    "this product, nor for any advice contained within it or for the use or reliance any reader "
    "may give to it."
)
WEEKEND, HOLIDAY = "#ECECEC", "#D2D2D2"  # as in panel a
MODELS = ("LightGBM", "Chronos-3 Large")
GROUP = {"acute": "acute", "other_inpatient": "other inpatient", "other_clinical": "other clinical"}
ALL = "#595959"

WEATHER = [  # group heading, rows (event, label), top to bottom
    ("Realised temperature", [("cold5", "daily mean ≤5 °C"), ("freeze", "minimum <0 °C"), ("warm18", "daily mean ≥18 °C")]),
    ("Realised precipitation", [("rain10", "rain ≥10 mm"), ("snow1", "snowfall ≥1 mm")]),
]
BRIEF_B = {  # visits, demand, sites, dates
    "cold5": (0.24, 2.39, 23, 52), "warm18": (2.21, 6.30, 23, 45), "rain10": (1.28, 0.40, 23, 83),
    "freeze": (0.38, 4.45, 23, 32), "snow1": (-0.77, 4.56, 22, 9),
}  # fmt: skip
MONTHS = ("both months", "November only", "December only", "neither month")
BRIEF_C = {"LightGBM": (4, 16, 5, 5), "Chronos-3 Large": (2, 7, 8, 13)}
STATES = {"off": "other temperature forecasts", "on": "subzero temperature forecast", "stale": "subzero, visits a week older"}
ROWS_D = [
    ("all", "all (31)"), ("acute", "acute (12)"), ("other_inpatient", "other inpatient (10)"),
    ("mental_health", "mental health (6)"), ("other_clinical", "other clinical (9)"),
]  # fmt: skip


def weather():
    d = pd.read_csv(VISITATION / "matched_contrasts.csv").drop(columns="attribution")
    d = d[d.service.eq("all") & d.lag_days.eq(0) & d.metric.isin(["visits", "imports"]) & d.event.isin(list(BRIEF_B))]
    assert len(d) == 10
    d = d.set_index(["event", "metric"])
    for e, (v, g, sites, dates) in BRIEF_B.items():
        assert (round(d.loc[(e, "visits"), "median"], 2), round(d.loc[(e, "imports"), "median"], 2)) == (v, g), e
        assert set(d.loc[e].sites) == {sites} and set(d.loc[e].dates) == {dates}, e
    fig = M.figure(81.0, 54.0)
    ax = M.axes_mm(fig, 27.5, 12.5, 52.0, 40.5)
    N.style_axis(ax)
    y, headings, rows_b = 0.0, [], []
    for heading, rows in WEATHER:
        headings.append((y, heading, 0.0))
        y += 0.95
        for event, label in rows:
            for metric, colour, at in (("visits", N.VISITS, y - 0.2), ("imports", N.IMPORT, y + 0.2)):
                r = d.loc[(event, metric)]
                ax.add_patch(Rectangle((r.p25, at - 0.15), r.p75 - r.p25, 0.3, fc=colour, alpha=0.45, lw=0, zorder=2))
                ax.plot([r["median"]] * 2, [at - 0.15, at + 0.15], color=colour, lw=1.6, solid_capstyle="butt", zorder=3)
            rows_b.append((y, f"{label}\n{r.dates:.0f} dates", 2.5))
            y += 1.1
        y += 0.05
    ax.set(ylim=(y - 0.45, -0.35), xlim=(-13, 11), xticks=[-10, -5, 0, 5, 10])
    row_labels(ax, 52.0, 26.5, rows_b)
    for h in headings:
        ax.text(-26.5 / 52.0, h[0], h[1], transform=ax.get_yaxis_transform(), ha="left", va="center", fontsize=TICK)
    N.reference(ax, x=0)
    ax.set_xlabel("Difference (% of site mean)", labelpad=1.5)
    fig.legend([Patch(fc=N.VISITS, alpha=0.6, lw=0), Patch(fc=N.IMPORT, alpha=0.6, lw=0)], ["visits", "grid demand"], loc="lower center",
               bbox_to_anchor=((27.5 + 26) / 81, 0.0), ncol=2, frameon=False, borderpad=0, fontsize=TICK, handlelength=1.4, handleheight=0.7, columnspacing=2.0)  # fmt: skip
    N.save(fig, "visits_weather", data=d.reset_index()[["event", "metric", "sites", "trusts", "dates", "site_days", "median", "p25", "p75"]], credit=CREDIT)


def months():
    s = pd.read_csv(SITES)
    s = s[np.isfinite(s.nov) & np.isfinite(s.dec)].copy()
    assert s.groupby("model").size().to_dict() == {m: 30 for m in MODELS} and not (s.nov.eq(0) | s.dec.eq(0)).any()
    a, b = s.nov < 0, s.dec < 0
    s["outcome"] = np.select([a & b, a & ~b, ~a & b], MONTHS[:3], MONTHS[3])
    n = s.groupby(["model", "outcome", "service"]).size().unstack(fill_value=0)[list(GROUP)]
    check = pd.read_csv(VISITATION / "repeatability.csv").set_index(["service", "model"])
    for m in MODELS:
        assert tuple(n.loc[m].sum(axis=1)[list(MONTHS)]) == BRIEF_C[m]
        for g in GROUP:  # independent count check, every service group
            x = n.loc[m][g].reindex(MONTHS, fill_value=0)
            r = check.loc[(g, m)]
            assert (x.iloc[0], x.iloc[0] + x.iloc[1], x.iloc[0] + x.iloc[2], x.sum()) == (r.both_months, r.better_nov, r.better_dec, r.paired_sites), (m, g)
    fig = M.figure(81.0, 54.0)
    w = 28.0
    for j, m in enumerate(MODELS):
        ax = M.axes_mm(fig, 18.5 + j * (w + 5.0), 12.5, w, 36.0)
        N.style_axis(ax)
        for i, o in enumerate(MONTHS):
            x = 1
            for g, name in GROUP.items():
                k = int(n.loc[(m, o), g])
                mk = N.GROUP3_MARKER[name]
                ax.plot(np.arange(x, x + k), np.full(k, i), ls="none", marker=mk, ms=F.marker_size(mk) * 0.95, color=N.GROUP3[name], mew=0, zorder=3)
                x += k
        ax.set(xlim=(0, 17), xticks=[0, 5, 10, 15], ylim=(3.6, -0.6), yticks=range(4))
        ax.set_yticklabels([o.replace(" ", "\n") for o in MONTHS] if j == 0 else [], linespacing=0.95)
        ax.set_title(m, fontsize=LABEL, pad=3)
    fig.text((18.5 + w + 2.5) / 81, 5.2 / 54, "Number of sites", ha="center", va="bottom", fontsize=LABEL)
    fig.legend([Line2D([], [], ls="none", marker=N.GROUP3_MARKER[k], ms=F.marker_size(N.GROUP3_MARKER[k]), color=N.GROUP3[k], mew=0) for k in GROUP.values()], list(GROUP.values()),
               loc="lower center", bbox_to_anchor=((18.5 + w + 2.5) / 81, 0.0), ncol=3, frameon=False, borderpad=0, fontsize=TICK, handletextpad=0.2, columnspacing=1.6)  # fmt: skip
    N.save(fig, "visits_months", data=n.reset_index(), credit=CREDIT)
    return s


def scatter(s):
    fig = M.figure(81.0, 60.0)
    for j, m in enumerate(MODELS):
        ax = M.axes_mm(fig, 11.0 + j * 35.5, 15.0, 33.0, 33.0)
        N.style_axis(ax)
        ax.add_patch(Rectangle((-1.05, -1.05), 1.05, 1.05, fc=WEEKEND, lw=0, zorder=0))
        for g, name in GROUP.items():
            x = s[s.model.eq(m) & s.service.eq(g)]
            mk = N.GROUP3_MARKER[name]
            ax.plot(x.nov, x.dec, ls="none", marker=mk, ms=F.marker_size(mk) * 0.9, color=N.GROUP3[name], mew=0)
        ax.set(xlim=(-1.05, 0.8), ylim=(-1.05, 0.8), xlabel="November", title=m)
        N.reference(ax, x=0, y=0)
    out, N.OUT = N.OUT, HERE / "private"
    N.save(fig, "visits_months_scatter", credit=CREDIT)
    N.OUT = out


def forecasts():
    d = pd.read_csv(VISITATION / "condition_contrasts.csv").drop(columns="attribution", errors="ignore")
    d = d[d.condition.eq("issued_freeze") & d.service.isin([k for k, _ in ROWS_D])].set_index(["model", "service"])
    assert len(d) == 10
    table = supplementary_table()
    for m in MODELS:
        for g, _ in ROWS_D:
            assert tuple(round(d.loc[(m, g), k], 3) for k in ("on", "stale", "off")) == table[(m, g)], (m, g)
    december = pd.read_csv(VISITATION / "weather_periods.csv").query("service == 'mental_health' and condition == 'issued_freeze'").set_index(["model", "period"])
    assert december.loc[("LightGBM", "dec"), "on"] > 0  # caption: no gain in December
    assert (december.loc[("LightGBM", "nov"), "cases"], december.loc[("LightGBM", "dec"), "cases"]) == (5792, 672)
    assert [round(d.loc[("LightGBM", "mental_health"), k], 3) for k in STATES] == [0.003, -0.229, -0.158]
    assert [round(d.loc[("Chronos-3 Large", "mental_health"), k], 3) for k in STATES] == [0.089, -0.202, -0.179]
    fig = M.figure(168.0, 49.0)
    w = 66.0
    for j, m in enumerate(MODELS):
        ax = M.axes_mm(fig, 27.5 + j * (w + 7.0), 12.5, w, 32.0)
        N.style_axis(ax)
        for i, (g, _) in enumerate(ROWS_D):
            name = GROUP.get(g, "other inpatient" if g == "mental_health" else None)
            colour, mk = (N.GROUP3[name], N.GROUP3_MARKER[name]) if name else (ALL, "D")
            for k, state in enumerate(STATES):
                ax.plot(d.loc[(m, g), state], i + (k - 1) * 0.25, ls="none", ms=F.marker_size(mk), zorder=3, **look(state, colour, mk))
        ax.set(ylim=(4.55, -0.55), xlim=(-0.27, 0.22), xticks=[-0.2, -0.1, 0, 0.1, 0.2])
        row_labels(ax, w, 26.5, [(i, t if j == 0 else "", 2.5 if g == "mental_health" else 0.0) for i, (g, t) in enumerate(ROWS_D)])
        N.reference(ax, x=0)
        ax.set_title(m, fontsize=LABEL, pad=3)
    fig.text((27.5 + w + 3.5) / 168, 5.2 / 49, "Change in CRPS on adding visits (percentage points)", ha="center", va="bottom", fontsize=LABEL)
    fig.legend([Line2D([], [], ls="none", ms=F.marker_size("D"), **look(k, ALL, "D")) for k in STATES], list(STATES.values()), loc="lower center",
               bbox_to_anchor=((27.5 + w + 3.5) / 168, 0.0), ncol=3, frameon=False, borderpad=0, fontsize=TICK, handletextpad=0.3, columnspacing=2.4)  # fmt: skip
    N.save(fig, "visits_forecasts", data=d.reset_index()[["model", "service", "sites", "trusts", "dates", "cases", *STATES]], credit=CREDIT)


def look(state, colour, marker):
    style = MarkerStyle(marker, fillstyle="left" if state == "stale" else "full", joinstyle="round")
    return dict(marker=style, mfc="white" if state == "off" else colour, markerfacecoloralt="white", mec=colour, mew=N.OPEN_EDGE)


def row_labels(ax, width, left, rows):
    """Left-aligned row labels; ``rows``: (y, text, indent in mm)."""
    ax.set_yticks([y for y, _, _ in rows if y is not None], [])
    for y, text, indent in rows:
        ax.text((indent - left) / width, y, text, transform=ax.get_yaxis_transform(), ha="left", va="center", fontsize=TICK, linespacing=0.95)


def supplementary_table():
    """Rows of Supplementary Table 16 as printed: subzero, subzero delayed, other days."""
    s = (PROFILES / "revision/supplements.tex").read_text()
    s = s.split("% Weather table start")[1].split("% Weather table end")[0]
    names = {"All sites": "all", "Acute hospitals": "acute", "Other inpatient sites": "other_inpatient", "Other clinical sites": "other_clinical", "Mental health sites": "mental_health"}
    out, model = {}, None
    for line in s.splitlines():
        if "\\emph{" in line:
            model = re.search(r"\\emph\{(.*?)\}", line).group(1)
        elif "&" in line:
            c = [x.strip(" $\\") for x in line.split("&")]
            out[(model, names[c[0]])] = tuple(float(x) for x in c[1:4])
    return out


def day_key():
    fig = M.figure(168.0, 4.0)
    fig.legend([Patch(fc=WEEKEND, lw=0), Patch(fc=HOLIDAY, lw=0)], ["weekend", "bank holiday"], loc="center", bbox_to_anchor=((13 + 75.5) / 168, 0.5), ncol=2,
               frameon=False, borderpad=0, fontsize=TICK, handlelength=1.8, handleheight=0.8, columnspacing=2.4)  # fmt: skip
    N.save(fig, "visits_day_key")


if __name__ == "__main__":
    N.OUT = HERE / "out"
    day_key()
    weather()
    s = months()
    forecasts()
    if "--scatter" in sys.argv:
        scatter(s)
