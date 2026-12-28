"""Third evening round of edits to the article (one time, 22 December 2026).

1. Geography moves from Figure 3 to the last figure, Figure 8, with London, rural and urban sites
   and the forecasts from meter history. Figures 1 to 7 return to their earlier numbers.
2. Figure 5 loses the latitude panel. Figure 6d shows the quantile score of the 99th percentile.
3. The caption of Figure 4d explains how to read the share above the 99th percentile.

    .venv/bin/python .../apply_places.py --folder FOLDER
"""

import argparse
import re
import shutil
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / "fig3_benchmark"))
from revise import swap  # noqa: E402

ORDER = [
    "framework",
    "data",
    "benchmark",
    "errors",
    "realised",
    "sources",
    "additions",
    "geography",
]
MAIN = {
    "geography/out": [
        "geography_sites",
        "places_national",
        "geography_curves",
        "places_temperature",
        "places_power",
        "places_crps",
        "places_key",
    ],
    "fig5_weather/out": ["weather_season", "peak_percentile_score"],
}
EXTRA = {"geography/out": ["geography_seasons", "geography_distance"]}
UNUSED = [
    "geography_adjusted",
    "weather_latitude",
    "peak_exceedance_inputs",
    "fig5a_kw",
    "fig5b_pct",
]
RUC = r"""

@misc{ruc21,
  author       = {{Office for National Statistics}},
  title        = {2021 Rural Urban Classification},
  year         = {2025},
  howpublished = {\href{https://www.ons.gov.uk/methodology/geography/geographicalproducts/ruralurbanclassifications/2021ruralurbanclassification}{Office for National Statistics}}
}
"""


def caption(name):
    return (HERE / "captions" / name).read_text().strip() + "\n"


def renumber(tex, extra=False):
    tex, n = re.subn(r"\\DisplayNumber\{fig:geography\}\{\d\}\n", "", tex)
    assert n == 1
    for i, name in enumerate(ORDER[:-1], 1):
        tex, n = re.subn(
            rf"\\DisplayNumber\{{fig:{name}\}}\{{\d\}}",
            lambda _, s=f"\\DisplayNumber{{fig:{name}}}{{{i}}}": s,
            tex,
        )
        assert n == 1, name
    tex = swap(
        tex,
        "\\DisplayNumber{fig:additions}{7}\n",
        "\\DisplayNumber{fig:additions}{7}\n\\DisplayNumber{fig:geography}{8}\n",
    )
    return swap(
        tex,
        "\\DisplayNumber{fig:weatherprofiles}{8}\n",
        "\\DisplayNumber{fig:weatherprofiles}{8}\n\\DisplayNumber{fig:seasondistance}{9}\n",
    )


TITLE = "\\subsection{Electricity use differed more between London and the rest of England than between north and south}\n\n"
NATIONAL = r"""Does electricity use depend on where in England a hospital stands? The national estates returns for 2024/25 give annual electricity use per floor area at 1,736 NHS sites in 197 trusts. The 269 London sites used 25\% more per square metre than sites elsewhere in England (95\% interval across trusts, 11--41\%) after we accounted for site type, floor area, age, combined heat and power and temperature (Fig.~\ref{fig:geography}b). Outside London, northern sites used 1\% more than southern sites ($-12$ to 15\%) and rural sites 3\% less than urban sites ($-12$ to 8\%). In the returns for 2025/26 these differences were 24\%, 5\% and $-3$\%.

Annual totals cannot show when a site drew its power. Only four of the 77 metered sites were in London and eight in rural areas, too few for a separate comparison, so we grouped the metered sites by latitude. """
FORECAST = r"""Differences in forecast accuracy also followed the mix of services. With meter history alone, weekly CRPS for Chronos-3 Large averaged 10.41\% in the northern third, 10.20\% in the middle third and 9.37\% in the southern third (Fig.~\ref{fig:geography}f). The gap of 1.05 percentage points between north and south ($-0.96$ to 4.72) closed when we gave both groups the same mix of services ($-0.01$ points, $-1.68$ to 1.76).

"""
FIGURE = r"""\begin{figure}[p]
\captionsetup{skip=3pt}
\panelrow{\panel{a}{geography_sites}\hfill\panel{b}{places_national}}
\panelrow{\panel{c}{geography_curves}}
\panelrow{\panel{d}{places_temperature}\hfill\panel{e}{places_power}\hfill\panel{f}{places_crps}}
\panelrow{\includegraphics{figures/places_key.pdf}}
"""


def cut(tex, start, stop):
    i = tex.index(start)
    j = tex.index(stop, i)
    assert tex.count(start) == 1
    return tex[:i] + tex[j:]


def main_text(tex):
    tex = renumber(tex)
    # Geography leaves its place after Figure 2; the paper agent's paragraphs move with it.
    start = "\\subsection{Geographical differences in demand depended on the mix of services}\n\n"
    stop = "\\subsection{Forecasting electricity demand from meter history and the calendar}"
    i = tex.index(start)
    block = tex[i + len(start) : tex.index("\\begin{figure}", i)]
    tex = cut(tex, start, stop)
    latitude = "At similar outdoor temperatures, the northern and southern thirds drew similar amounts of power"
    i = tex.index(latitude)
    response = tex[i : tex.index("\n\n", i) + 2]
    tex = swap(tex, response, "")
    power, shape, distance = block.strip().split("\n\n")
    power = swap(
        power,
        "After ranking the 77 sites by latitude, we found that the northern third",
        "The northern third",
    )
    power = swap(
        power,
        "(Fig.~\\ref{fig:geography}a,b)",
        "(Fig.~\\ref{fig:geography}a and Supplementary Fig.~\\suppref{fig:seasondistance}a)",
    )
    power = swap(power, "\\ref{fig:geography}d", "\\ref{fig:geography}e")
    shape = swap(shape, "(Fig.~\\ref{fig:geography}b,c)", "(Fig.~\\ref{fig:geography}c)")
    distance = swap(
        distance,
        "(Fig.~\\ref{fig:geography}e)",
        "(Supplementary Fig.~\\suppref{fig:seasondistance}b)",
    )
    response = swap(response, "\\ref{fig:realised}e", "\\ref{fig:geography}d")
    section = (
        TITLE + NATIONAL + power + "\n\n" + shape + "\n\n" + response + FORECAST + distance + "\n\n"
    )
    after = "\\subsection{The sequence of forecast errors mattered for daily peaks}"
    figure = (
        FIGURE
        + caption("fig_places.tex")
        + "\\label{fig:geography}\n\\end{figure}\n\n"
    )
    tex = swap(tex, after, section + figure + after)
    # Figure 5: the latitude panel leaves.
    tex = swap(
        tex,
        "\\panelrow{\\panel{e}{weather_latitude}\\hfill\\panel{f}{weather_season}}",
        "\\panelrow{\\panel{e}{weather_season}}",
    )
    tex = cut(
        tex,
        "\\newline\\textbf{e}, Grouping sites by latitude and days by the same",
        "\\newline\\textbf{f}, Points show the difference in daily demand",
    )
    tex = swap(
        tex,
        "\\newline\\textbf{f}, Points show the difference in daily demand",
        "\\newline\\textbf{e}, Points show the difference in daily demand",
    )
    tex = swap(tex, "\\ref{fig:realised}f)", "\\ref{fig:realised}e)")
    tex = swap(
        tex,
        "For the latitude comparison we used",
        "For the latitude comparison (Fig.~\\ref{fig:geography}d) we used",
    )
    # Figure 6d: quantile score of the 99th percentile.
    tex = swap(tex, "{peak_exceedance_inputs}", "{peak_percentile_score}")
    i = tex.index("\\newline\\textbf{d}, On day 7 the share of daily peaks exceeding")
    j = tex.index(" Contains ECMWF open data (CC BY 4.0).}", i)
    tex = (
        tex[:i]
        + (
            "\\newline\\textbf{d}, The quantile score assesses how well the forecast 99th percentile marks an upper limit for the daily peak. Lower scores are better. The score rises when a peak exceeds the limit, and also when the limit lies far above the peak, so a forecast gains nothing by simply predicting very high values. The advantage of temperature grows with lead time. Points average all 77 sites and bars follow \\textbf{b,c}."
        )
        + tex[j:]
    )
    i = tex.index("Temperature forecasts also helped correct the overly high upper limits")
    j = tex.index("\n\n", i)
    old = tex[i:j]
    assert "At acute hospitals it averaged only 0.50\\%." in old
    tex = (
        tex[:i]
        + (
            "Temperature forecasts also helped correct the overly high upper limits in Fig.~\\ref{fig:errors}d. If the 99th percentile were exact, 1\\% of daily maxima would exceed it. With the calendar alone just 0.04\\% did so on the seventh date, because the limit was set too high. With temperature the share was 0.89\\%. Across the seven dates it ranged from 0.75\\% to 0.89\\% for all sites combined. At acute hospitals it averaged only 0.50\\%.\n\n"
            "A share close to 1\\% shows that the limit is exceeded as often as intended, but not how far it lies from the peaks. The quantile score takes both into account. On the seventh date it was 2.35\\% of mean demand with temperature, compared with 3.64\\% with the calendar and 3.21\\% with meter history alone (Fig.~\\ref{fig:sources}d). Over all seven dates temperature improved on the calendar at 72 of 77 sites."
        )
        + tex[j:]
    )
    tex = swap(
        tex,
        "adding temperature forecasts brought the share close to 1\\% on all seven dates (Fig.~\\ref{fig:sources}d).",
        "adding temperature forecasts brought the share close to 1\\% on all seven dates and lowered the quantile score of this percentile (Fig.~\\ref{fig:sources}d).",
    )
    tex = swap(
        tex,
        "The upper-weighted score multiplies the loss",
        "For the 99th percentile of the daily maximum (Fig.~\\ref{fig:sources}d) we report twice the quantile loss at $\\alpha=0.99$. This equals 1.98 times the amount by which a peak exceeded the percentile, or 0.02 times the amount by which it fell below. The upper-weighted score multiplies the loss",
    )
    # Figure 4d: how to read the share.
    tex = swap(
        tex,
        "This indicates that the upper limit was generally too high.",
        "This indicates that the upper limit was generally too high. The share shows whether the limit was calibrated, not how large the errors were.",
    )
    # Methods and data.
    tex = swap(
        tex,
        "(Figs.~\\ref{fig:data},~\\ref{fig:geography} and~\\ref{fig:realised})",
        "(Figs.~\\ref{fig:data},~\\ref{fig:realised} and~\\ref{fig:geography})",
    )
    tex = swap(
        tex,
        "To compare the three latitude groups we used complete days",
        "For the national comparison we used annual returns for 2024/25, repeated with 2025/26~\\cite{eric24,eric25}, and the 2021 Rural Urban Classification~\\cite{ruc21} of the small area containing each site (Method details). To compare the three latitude groups we used complete days",
    )
    return swap(
        tex,
        "\\href{https://www.gov.uk/bank-holidays}{bank holidays} and ONS postcode centroids",
        "\\href{https://www.gov.uk/bank-holidays}{bank holidays}, the 2021 Rural Urban Classification~\\cite{ruc21} and ONS postcode centroids",
    )


METHOD = r"""For the national comparison we used the clinical sites in the estates returns that reported electricity use and gross internal area, had a postcode position and used between 10 and 500\,kWh per m$^2$ in the year. This gave 1,736 sites in 197 trusts for 2024/25 and 1,734 sites in 195 trusts for 2025/26. Electricity use is the electricity supplied to the site plus output from combined heat and power (CHP) units minus exports. We regressed its logarithm per floor area on an indicator for London, then, without London, on an indicator for the north or for rural location. North comprises the NHS regions North East and Yorkshire and North West. South comprises East of England, South East and South West. The full model added site type (acute, community, mental health and non-inpatient), log floor area and its square with a separate slope for acute sites, mean construction year, reported CHP output and mean ERA5 temperature from April to March. A site is rural if the 2021 lower layer super output area at its position belongs to a rural class of the 2021 Rural Urban Classification. Intervals use 3,999 sets of exponential weights on trusts.

For forecasts we averaged each site's CRPS with meter history alone within each latitude third. The common mix of services uses the weights above. Intervals use 3,999 sets of exponential weights on trusts and treat the test dates as fixed.

"""
RESULT = r"""\subsection{Electricity use and forecasts in different parts of England}

Before any adjustment, sites in London used 22\% more electricity per floor area than sites elsewhere in 2024/25 (95\% interval across trusts, 5--44\%). With site type, floor area, age, CHP and temperature the difference was 25\% (11--41\%), and in 2025/26 it was 24\% (13--36\%). Outside London, the corresponding differences between north and south were 1\% ($-12$ to 15\%) and 5\% ($-12$ to 26\%). Rural sites used 3\% less than urban sites in both years ($-12$ to 8\% and $-12$ to 6\%), with 113 and 119 rural sites. The returns describe whole years and cannot show when the electricity was used. Differences may also reflect services or equipment that the returns do not record.

On day 1, forecasts from meter history alone had a mean CRPS of 7.75\% in the northern third and 7.88\% in the southern third. By day 7 the scores were 11.82\% and 10.12\%. With the same mix of services in both groups, the difference on day 7 was 0.20 percentage points ($-1.66$ to 2.10).

\begin{figure}[!ht]
\panelrow{\panel{a}{geography_seasons}\hfill\panel{b}{geography_distance}}
"""


def supplement(tex):
    tex = renumber(tex)
    n = "\\subsection{Calendar-day forecasts of public holidays and the weekend reduction}"
    tex = swap(tex, n, METHOD + n)
    tex = swap(
        tex,
        "(Fig.~\\paperref{fig:geography}a,b)",
        "(Fig.~\\paperref{fig:geography}a and Supplementary Fig.~\\ref{fig:seasondistance}a)",
    )
    tex = swap(
        tex, "(Fig.~\\paperref{fig:geography}e)", "(Supplementary Fig.~\\ref{fig:seasondistance}b)"
    )
    tex = swap(tex, "\\paperref{fig:realised}f", "\\paperref{fig:realised}e")
    tex = swap(
        tex,
        "to 0.92\\% with the calendar and temperature (compare Fig.~\\paperref{fig:sources}d).",
        "to 0.92\\% with the calendar and temperature. The corresponding shares for Chronos-3 Large were 0.04\\% and 0.89\\%.",
    )
    n = "\\subsection{Settings of the transformer}"
    return swap(
        tex,
        n,
        RESULT
        + caption("fig_season_distance.tex")
        + "\\label{fig:seasondistance}\n\\end{figure}\n\n"
        + n,
    )


def apply(folder):
    main = main_text((folder / "main.tex").read_text())
    extra = supplement((folder / "supplements.tex").read_text())
    for groups in (MAIN, EXTRA):
        for source, names in groups.items():
            for n in names:
                shutil.copyfile(HERE / source / f"{n}.pdf", folder / f"figures/{n}.pdf")
    for n in UNUSED:
        assert n not in main + extra, n
        (folder / f"figures/{n}.pdf").unlink(missing_ok=True)
    bib = (folder / "references.bib").read_text()
    assert "ruc21" not in bib
    (folder / "references.bib").write_text(bib.rstrip() + RUC)
    (folder / "main.tex").write_text(main)
    (folder / "supplements.tex").write_text(extra)
    print(f"Updated {folder}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--folder", type=Path, required=True)
    apply(parser.parse_args().folder)
