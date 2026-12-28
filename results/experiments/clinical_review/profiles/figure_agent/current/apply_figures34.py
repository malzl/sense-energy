"""Put Fig. 3c,d and Fig. 4c-e into the article (one time, 22 December 2026).

    .venv/bin/python results/experiments/clinical_review/profiles/figure_agent/current/apply_figures34.py --folder FOLDER

Every edit names the passage it replaces. If one is missing, nothing is written. Numbers come
from fig4_peaks/data and data/24h, and are formatted here.
"""

import argparse
import json
import shutil
import sys
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / "fig3_benchmark"))
from revise import between, swap  # noqa: E402

CI = "(95\\% confidence interval, "
NEW = ["accuracy_chp", "accuracy_day_type", "peak_lead", "peak_variation", "peak_exceedance"]


def text(name):
    return (HERE / "captions" / name).read_text().strip() + "\n"


def main_text(tex):
    p = pd.read_csv(HERE / "fig4_peaks/data/peak_by_day.csv").set_index(["group", "day"])
    e = pd.read_csv(HERE / "fig4_peaks/data/exceed99.csv").query("group == 'All'")
    e = e.set_index(["target", "day"])
    r = json.loads((HERE / "fig4_peaks/data/peak_drivers.json").read_text())

    def at(group, day, ci=False):
        x = p.loc[(group, day)]
        return f"{x.crps_pct:.2f}\\%" + (f" ({x.lo95:.2f}--{x.hi95:.2f}\\%)" if ci else "")

    def above(target, day):
        x = e.loc[(target, day)]
        return f"{x.above_pct:.2f}\\% on day {day} ({x.lo95:.2f}--{x.hi95:.2f}\\%)"

    def rise(group):
        return f"{p.crps_pct[group, 7] - p.crps_pct[group, 1]:.1f}"

    # Figure 3
    tex = swap(
        tex,
        "% Reserved for the figure agent. \\panelrow{\\panel{c}{benchmark_placeholder}}\n",
        "\\panelrow{\\panel{c}{accuracy_chp}\\hfill\\panel{d}{accuracy_day_type}}\n",
    )
    old = "Table~\\ref{tab:benchmark} gives the weekly scores of all eleven forecasts.}\n\\label{fig:benchmark}"
    tex = swap(
        tex, old, old.split("}\n")[0] + "\n" + text("fig3_cd.tex") + "\\label{fig:benchmark}"
    )
    old = "Mean absolute error rose from 11.02\\% to 14.81\\% (Fig.~\\ref{fig:benchmark}a,b)."
    tex = swap(
        tex,
        old,
        old
        + " Errors grew most at the 11 sites reporting CHP units, where CRPS rose from 11.09\\% to "
        "20.37\\%. At the 46 sites reporting none it rose from 6.80\\% to 8.63\\% "
        "(Fig.~\\ref{fig:benchmark}c).",
    )
    tex = swap(tex, "(Supplementary Fig.~\\suppref{fig:leads}c)", "(Fig.~\\ref{fig:benchmark}d)")
    tex = swap(
        tex,
        "For Supplementary Fig.~\\suppref{fig:leads}c, we grouped",
        "For Fig.~\\ref{fig:benchmark}d, we grouped",
    )

    # Figure 4
    tex = swap(
        tex,
        "\\panelrow{\\panel{c}{errors_map}\\hfill\\panel{d}{errors_growth}}",
        "\\panelrow{\\panel{c}{peak_lead}\\hfill\\panel{d}{peak_variation}\\hfill\\panel{e}{peak_exceedance}}",
    )
    tex = between(
        tex,
        "\\newline\\textbf{c}, Upper-weighted CRPS of the same forecasts for each three-hour",
        "\\label{fig:errors}",
        text("fig4_cde.tex"),
    )
    tex = swap(
        tex,
        "\\caption{\\textbf{Variation in forecast errors across sites and lead times.}",
        "\\caption{\\textbf{Forecast errors across sites and for daily peaks.}",
    )
    tex = swap(
        tex,
        "1.30 at other clinical sites (1.25--1.38). On every lead day, scores were higher during the working day than at night (Fig.~\\ref{fig:errors}c).",
        "1.30 at other clinical sites (1.25--1.38, Supplementary Fig.~\\suppref{fig:leads}a).",
    )
    tex = between(
        tex,
        "Eleven sites reported combined heat and power (CHP) units, eight of them acute hospitals.",
        " A comparison restricted to identical target half-hours",
        "Eight of the 11 sites reporting CHP units were acute hospitals. The 11 sites accounted for "
        "44.6\\% (95\\% confidence interval, 38.6--51.1\\%) of the summed increase in ordinary CRPS from "
        "day 1 to day 7 across the 77 sites. Their mean increase was 7.45 percentage points larger than "
        "at the 46 sites reporting none (5.91--9.44).",
    )
    tex = swap(
        tex,
        "(rank correlation 0.60, Supplementary Fig.~\\suppref{fig:leads}a,b)",
        "(rank correlation 0.60, Supplementary Fig.~\\suppref{fig:leads}b)",
    )
    v, m = r["peak_cv"], r["peak_to_mean"]
    share = r["rank_variance_explained"]
    ratio = r["peak_to_mean_by_service"]
    peaks = (
        "We also forecast the maximum of each of the next seven full calendar dates directly. Its mean "
        f"CRPS rose from {at('All', 1, True).replace('(', CI)} on the first date to {at('All', 7, True)} on the seventh. "
        "Peaks were hardest to forecast at the eight acute hospitals reporting CHP units, where CRPS rose "
        f"from {at('Acute, CHP reported', 1)} to {at('Acute, CHP reported', 7)}. At the three acute "
        f"hospitals reporting none it rose from {at('Acute, no CHP reported', 1)} to "
        f"{at('Acute, no CHP reported', 7)}. The increases at other inpatient and other clinical sites "
        f"were {rise('Other inpatient')} and {rise('Other clinical')} percentage points "
        "(Fig.~\\ref{fig:errors}c).\n\n"
        "Peak forecasts were least accurate at sites where the peak had already varied most from one "
        f"weekday to the next. The rank correlation between this earlier variation and CRPS was "
        f"{v['spearman']:.2f} (Fig.~\\ref{{fig:errors}}d). It was {v['without_acute']:.2f} when we "
        f"excluded acute hospitals. Variation accounted for {100 * share['variation']:.0f}\\% of the "
        f"variance in site ranks, compared with {100 * share['service_and_chp']:.0f}\\% for service group "
        "and reported CHP together. The height of the peak relative to the day's mean was also related to "
        f"CRPS (rank correlation {m['spearman']:.2f}), but differed little between service groups, with "
        f"averages of {ratio[0]:.2f} at acute hospitals, {ratio[1]:.2f} at other inpatient sites and "
        f"{ratio[2]:.2f} at other clinical sites.\n\n"
        "The highest forecast quantiles became more cautious with lead time. If the 99th percentile were "
        "exact, 1\\% of readings would exceed it. For Chronos-3 Large the share was "
        f"{above('half-hours', 1).replace('(', CI)} and {above('half-hours', 7)}. For the daily maximum it was "
        f"{above('daily peak', 1)} and {above('daily peak', 7)[:-1]}, Fig.~\\ref{{fig:errors}}e)."
    )
    start = tex.index(
        "We also forecast the daily maximum directly. From the first to the sixth full"
    )
    end = tex.index("\n", start)
    moved = tex[start:end]
    tex = tex[:start] + peaks + tex[end:]
    tex = swap(
        tex,
        "for Chronos-3 Large with meter history alone. For LightGBM, the figure was 3.89\\%",
        "for Chronos-3 Large with meter history alone (Fig.~\\ref{fig:errors}e). For LightGBM, the figure was 3.89\\%",
    )
    head = "For the seven-day forecasts, we applied the same head to each full calendar date after issue, using meter history alone."
    tex = swap(
        tex,
        head,
        head
        + " We measured earlier variation in the peak as the standard deviation of a site's daily "
        "maximum on complete ordinary weekdays during estimation, divided by its mean "
        "(Fig.~\\ref{fig:errors}d).",
    )
    return tex, moved


def supplement(tex, moved):
    p = pd.read_csv(HERE / "fig4_peaks/data/peak_by_day.csv").query("group == 'All'")
    share = json.loads((HERE / "fig4_peaks/data/peak_drivers.json").read_text())[
        "rank_variance_explained"
    ]
    moved = swap(moved, " (1.19--1.43, Fig.~\\ref{fig:errors}d).", " (1.19--1.43).")
    moved = swap(
        moved,
        "We also forecast the daily maximum directly. From",
        "We compared the growth of errors for half-hours and for the daily maximum. From",
    )
    assert "ref{" not in moved
    tex = swap(
        tex,
        "For the comparison of half-hours and daily peaks (Fig.~\\paperref{fig:errors}d), both scores covered",
        moved + "\n\nBoth scores covered",
    )
    old = "With unweighted CRPS the ratio was 1.21 (1.14--1.30).\n"
    tex = swap(
        tex,
        old,
        old + "\nFor Fig.~\\paperref{fig:errors}c,d we scored "
        f"{p.forecasts.sum():,} forecasts of the maximum over seven dates. Chronos-3 forecasts the maximum "
        "of a complete date, so the seventh date extends 7.5 hours beyond the last half-hour in the other "
        "comparisons. The rank correlation between earlier variation in the peak and its CRPS ranged from "
        "0.74 to 0.82 when we omitted one trust at a time and was 0.77 for Chronos-3 Base. Larger peaks "
        "tend to have larger errors. When we divided CRPS by each site's mean weekday peak instead of its "
        "mean demand, the correlation was 0.82 with earlier variation and 0.48 with the ratio of the peak "
        "to the day's mean. To compare site characteristics, we fitted linear regressions to the ranks of "
        f"the 77 peak scores. Earlier variation accounted for {100 * share['variation']:.0f}\\% of their "
        f"variance, reported CHP status for {100 * share['chp']:.0f}\\% and service group for "
        f"{100 * share['service']:.0f}\\%. Service group and CHP status together, with a separate term for "
        f"acute hospitals reporting units, accounted for {100 * share['service_and_chp']:.0f}\\%.\n",
    )
    old = "on day 7 (95\\% confidence interval, 0.02--0.06\\%)."
    tex = swap(tex, old, old[:-2] + ", Fig.~\\paperref{fig:errors}e).")
    tex = swap(
        tex,
        "kept the 20 without this information separate (Supplementary Fig.~\\ref{fig:leads}a).",
        "kept the 20 without this information separate (Fig.~\\paperref{fig:benchmark}c). At those 20 sites CRPS rose from 9.09\\% on day 1 to 11.22\\% on day 7.",
    )
    tex = swap(
        tex,
        "In Supplementary Fig.~\\ref{fig:leads}c the bars span the interquartile range of site means for each target day type. We grouped each half-hour",
        "For Fig.~\\paperref{fig:benchmark}d we grouped each half-hour",
    )
    tex = swap(
        tex,
        "\\panelrow{\\panel{a}{errors_generation}\\hfill\\panel{b}{errors_variation}}\n\\panelrow{\\panel{c}{fig5c_weekday}}\n",
        "\\panelrow{\\panel{a}{errors_lead}\\hfill\\panel{b}{errors_variation}}\n",
    )
    return between(
        tex,
        "\\caption{\\textbf{Forecast errors by reported generation, earlier variation and day of the week.}",
        "\\label{fig:leads}",
        text("fig_leads_ab.tex"),
    )


def apply(folder):
    main, extra = (folder / "main.tex").read_text(), (folder / "supplements.tex").read_text()
    main, moved = main_text(main)
    extra = supplement(extra, moved)
    (folder / "main.tex").write_text(main)
    (folder / "supplements.tex").write_text(extra)
    for n in NEW:
        shutil.copyfile(HERE / f"out34/{n}.pdf", folder / f"figures/{n}.pdf")
    shutil.copyfile(HERE / "fig4_peaks/out/errors_lead.pdf", folder / "figures/errors_lead.pdf")
    print(f"Updated {folder}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--folder", type=Path, required=True)
    apply(parser.parse_args().folder)
