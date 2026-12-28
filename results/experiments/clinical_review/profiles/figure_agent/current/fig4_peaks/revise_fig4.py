"""Changes to the article and supplement for the new Fig. 4 and Supplementary Fig. 7.

Runs after ``../fig3_benchmark/revise.py`` (``../integrate.py`` applies both). Every edit names the
passage it replaces and stops if that passage is missing. Numbers come from ``data/``.
"""

import json
import sys
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
CURRENT = HERE.parent
sys.path.insert(0, str(CURRENT / "fig3_benchmark"))
from revise import between, swap  # noqa: E402

PANELS = {  # name in the article: file here
    "errors_map": "fig4_peaks_map",
    "errors_growth": "fig4_peaks_growth",
    "errors_generation": "errors_generation",
    "errors_variation": "errors_variation",
}
WORDS = {2: "two", 3: "three", 4: "four", 5: "five"}


def caption(name):
    return (CURRENT / f"captions/{name}.tex").read_text().strip() + "\n"


def upper(group):
    d = pd.read_csv(HERE / "data/upper_by_day.csv")
    d = d[d.method.eq("Chronos-3 Large") & d.group.eq(group)].set_index("lead_day")
    return d.upper_pct[1], d.upper_pct[7], d.loc[7]


def growth(group, model="large", score="upper"):
    d = pd.read_csv(HERE / "data/growth_checks.csv")
    return d[d.model.eq(model) & d.score.eq(score) & d.group.eq(group)].iloc[0]


def lead(group):
    d = pd.read_csv(CURRENT / "data/24h/fig4_lead.csv")
    return d[d.method.eq("large") & d.group.eq(group)].set_index("lead_day")


def contrast():
    d = pd.read_csv(CURRENT / "data/24h/fig4_checks.csv")
    d = d[d.method.eq("large") & d.population.eq("All") & d.measure.eq("day7_minus_day1")]
    return d.iloc[0]


def numbering(tex):
    old = "\\DisplayNumber{fig:trusts}{6}\n"
    return swap(tex, old, old + "\\DisplayNumber{fig:leads}{7}\n")


def results_text():
    a1, a7, a = upper("Acute")
    i, c = upper("Other inpatient")[2], upper("Other clinical")[2]
    g, u, z, k = growth("Acute"), lead("Reported units"), lead("Reported zero"), contrast()
    rho = pd.read_csv(CURRENT / "data/24h/fig4_associations.csv")
    rho = rho[rho.feature.eq("weekday_cv") & rho.population.eq("All")].spearman.iloc[0]
    h = pd.read_csv(CURRENT / "data/24h/fig4_share.csv")
    h = h[h.method.eq("large") & h.group.eq("Reported units")].iloc[0]
    return (
        "Errors in the upper quantiles grew fastest at acute hospitals. We weighted CRPS towards "
        "these quantiles, which matter when planning for high imports~\\cite{gneiting2011}. At "
        f"acute hospitals, the mean score doubled from {a1:.2f}\\% on day 1 to {a7:.2f}\\% on "
        f"day 7 (ratio {a.upper_ratio_to_day1:.2f}, 95\\% confidence interval {a.ratio_lo95:.2f}--"
        f"{a.ratio_hi95:.2f}). It rose by a factor of {i.upper_ratio_to_day1:.2f} at other "
        f"inpatient sites ({i.ratio_lo95:.2f}--{i.ratio_hi95:.2f}) and {c.upper_ratio_to_day1:.2f} "
        f"at other clinical sites ({c.ratio_lo95:.2f}--{c.ratio_hi95:.2f}). On every lead day, scores "
        "were higher during the working day than at night (Fig.~\\ref{fig:errors}c).\n\n"
        "Sites that generate electricity accounted for a large share of the increase in CRPS. The 11 "
        "sites reporting combined heat and power (CHP) units, eight of them acute hospitals, "
        f"contributed {h.share_of_increase_pct:.1f}\\% of the summed increase across all 77 sites "
        f"between day 1 and day 7 ({h.share_of_increase_pct_lo95:.1f}--"
        f"{h.share_of_increase_pct_hi95:.1f}). Their mean CRPS "
        f"rose from {u.crps_pct[1]:.2f}\\% to {u.crps_pct[7]:.2f}\\%. At the 46 "
        f"sites reporting none, it rose from {z.crps_pct[1]:.2f}\\% to {z.crps_pct[7]:.2f}\\%. The "
        f"increases differed by {k.difference_pp:.2f} percentage points "
        f"({k.difference_pp_lo95:.2f}--{k.difference_pp_hi95:.2f}, Supplementary "
        "Fig.~\\suppref{fig:leads}a). Sites whose weekday demand had varied more before validation "
        f"also saw larger increases (rank correlation {rho:.2f}, Supplementary "
        "Fig.~\\suppref{fig:leads}b). The annual estates return gives no half-hourly generator "
        "output, so we could not test whether changes in generation caused these errors.\n\n"
        "At some of these hospitals, forecasts of single half-hours lost more of their early "
        "accuracy than forecasts of the daily peak. We compared the first and sixth full calendar "
        "dates after issue and used Chronos-3 Large to forecast the maximum of each date directly. At "
        f"acute hospitals, the upper-weighted score for half-hours grew by a factor of "
        f"{g.half_ratio:.2f} ({g.half_ratio_lo95:.2f}--{g.half_ratio_hi95:.2f}) and that for the "
        f"daily peak by {g.peak_ratio:.2f} ({g.peak_ratio_lo95:.2f}--{g.peak_ratio_hi95:.2f}). "
        f"Peak forecasts began with a larger error, {g.peak_first:.2f}\\% compared with "
        f"{g.half_first:.2f}\\%. In percentage points the two increases were therefore similar "
        f"({g.peak_increase:.2f} for the peak and {g.half_increase:.2f} for half-hours, difference "
        f"{g.increase_difference:.2f}, 95\\% confidence interval ${g.increase_difference_lo95:.2f}$ "
        f"to {g.increase_difference_hi95:.2f}). The factor for half-hours exceeded that for the "
        "peak by more than a fifth at five acute hospitals, all reporting CHP, and at no other "
        "site (Fig.~\\ref{fig:errors}d).\n\n"
    )


def main_fig4(tex):
    tex = numbering(tex)
    figure = (
        "\\begin{figure}[p]\n\\panelrow{\\panel{a}{fig5a_kw}\\hfill\\panel{b}{fig5b_pct}}\n"
        "\\panelrow{\\panel{c}{errors_map}\\hfill\\panel{d}{errors_growth}}\n"
        + caption("fig4_errors")
        + "\\label{fig:errors}\n"
    )
    first = "\\begin{figure}[p]\n\\panelrow{\\panel{a}{fig5a_kw}"
    i = tex.index("\\end{figure}", tex.index(first))
    assert tex.count(first) == 1 and "\\label{fig:errors}" in tex[tex.index(first) : i]
    tex = tex[: tex.index(first)] + figure + tex[i:]
    tex = swap(
        tex,
        "All three groups had lower mean scores on Sundays than on ordinary weekdays.",
        results_text() + "All three groups had lower mean scores on Sundays than on ordinary "
        "weekdays.",
    )
    tex = swap(
        tex,
        "rose from 4.54\\% to 12.89\\% (Fig.~\\ref{fig:errors}c).",
        "rose from 4.54\\% to 12.89\\% (Supplementary Fig.~\\suppref{fig:leads}c).",
    )
    tex = between(
        tex,
        "Chronos-3 Large had the lowest mean CRPS at 60 sites on day 1",
        "We also examined whether each site's usual weekend pattern",
        "",
    )
    tex = swap(
        tex,
        "For Fig.~\\ref{fig:errors}c, we grouped observations by the target date",
        "For Supplementary Fig.~\\suppref{fig:leads}c, we grouped observations by the target date",
    )
    tex = swap(
        tex,
        "We used this fixed threshold at every lead. ",
        "We used this fixed threshold at every lead. CRPS also equals twice the integral of the "
        "quantile loss over all probabilities $\\alpha$ between zero and one. The upper-weighted "
        "score multiplies the loss at each $\\alpha$ by $\\alpha^2$ before "
        "integration~\\cite{gneiting2011}. ",
    )
    old = "We selected the 48 intervals of the target date, excluding the 15 intervals between "
    old += "issue and midnight."
    return swap(
        tex,
        old,
        old
        + " For the seven-day forecasts, we applied the same head to each full calendar date after "
        "issue, using meter history alone.",
    )


def supplement_fig4(tex):
    tex = numbering(tex)
    tex = swap(
        tex,
        "In Fig.~\\paperref{fig:errors}c the bars span",
        "In Supplementary Fig.~\\ref{fig:leads}c the bars span",
    )
    counts = json.loads((CURRENT / "fig3_benchmark/data/lowest.json").read_text())
    d1, d7 = counts["day_1"], counts["day_7"]
    assert set(d1) == set(d7) == {"Chronos-3 Large", "Chronos-3 Base"}, counts
    tex = swap(
        tex,
        "Site rankings describe the test sample.",
        f"Chronos-3 Large had the lowest mean CRPS of all eleven methods at {d1['Chronos-3 Large']} "
        f"sites on day 1 and {d7['Chronos-3 Large']} on day 7, and Chronos-3 Base at the others. The "
        "median difference between the two lowest scores was 0.04 percentage points on day 1 and "
        "0.08 on day 7. These rankings describe the test sample.",
    )
    b, p, n = growth("Acute", "base"), growth("Acute", score="crps"), growth("Acute")
    everyone = growth("All")
    t = pd.read_csv(HERE / "data/tail_by_day.csv")
    t = t[t.level.eq(0.99)].set_index(["method", "lead_day"]).above_pct
    k = contrast()
    new = (
        "\\subsection{Forecast errors by lead time, on-site generation and day of the week}\n\n"
        "The estates return for 2023/24 records the number of fossil-fuel-led combined heat and "
        "power (CHP) units at each site. We compared the 11 sites reporting units with the 46 "
        "reporting none and kept the 20 without this information separate (Supplementary "
        "Fig.~\\ref{fig:leads}a). The difference between their increases in CRPS from day 1 to day 7 "
        f"was {k.difference_pp:.2f} percentage points. It ranged from {k.omit_trust_min:.2f} to "
        f"{k.omit_trust_max:.2f} when we omitted one trust at a time. Eight of the 11 sites are acute "
        "hospitals, so service and generation cannot be separated fully. We measured earlier "
        "variation as the standard deviation of complete ordinary weekday totals divided by their "
        "mean, using readings through 30 January 2025 (Supplementary Fig.~\\ref{fig:leads}b).\n\n"
        "For the comparison of half-hours and daily peaks (Fig.~\\paperref{fig:errors}d), both scores "
        "covered the same full calendar dates after issue. The first date began 7.5 hours after issue. "
        "The sixth was the last to lie wholly within the 336 half-hours. The first and sixth dates "
        f"supplied {everyone.forecasts_half:,.0f} half-hourly forecasts and "
        f"{everyone.forecasts_peak:,.0f} forecasts of the maximum. The maximum also required an original "
        "reading in all 48 half-hours of the date. At acute hospitals, the growth factor for half-hours divided by that for the peak "
        f"was {n.ratio_of_ratios:.2f} (95\\% confidence interval {n.ratio_of_ratios_lo95:.2f}--"
        f"{n.ratio_of_ratios_hi95:.2f}) for Chronos-3 Large and {b.ratio_of_ratios:.2f} "
        f"({b.ratio_of_ratios_lo95:.2f}--{b.ratio_of_ratios_hi95:.2f}) for Chronos-3 Base. Omitting one "
        f"trust at a time gave {n.leave_one_trust_min:.2f} to {n.leave_one_trust_max:.2f} for Chronos-3 "
        f"Large. With unweighted CRPS the ratio was {p.ratio_of_ratios:.2f} "
        f"({p.ratio_of_ratios_lo95:.2f}--{p.ratio_of_ratios_hi95:.2f}). We chose the threshold of one "
        "fifth after seeing the results, so the count of five hospitals is descriptive.\n\n"
        "The highest quantiles of Chronos-3 were too high at long leads. If the forecasts were "
        "calibrated, 1\\% of readings would exceed the 0.99 quantile. For Chronos-3 Large the share "
        f"was {t['Chronos-3 Large', 1]:.2f}\\% on day 1 and {t['Chronos-3 Large', 7]:.2f}\\% on day 7. "
        f"For Chronos-2 it was {t['Chronos-2', 1]:.2f}\\% and {t['Chronos-2', 7]:.2f}\\%, and for "
        f"LightGBM {t['LightGBM', 1]:.2f}\\% and {t['LightGBM', 7]:.2f}\\%.\n\n"
        "\\begin{figure}[!ht]\n"
        "\\panelrow{\\panel{a}{errors_generation}\\hfill\\panel{b}{errors_variation}}\n"
        "\\panelrow{\\panel{c}{fig5c_weekday}}\n" + caption("fig_leads") + "\\label{fig:leads}\n"
        "\\end{figure}\n\n"
    )
    head = "\\subsection{Quantile resolution in calendar-day peak forecasts}"
    if "\\subsection{Settings of the transformer}" in tex:
        head = "\\subsection{Settings of the transformer}"
    return swap(tex, head, new + head)
