"""Fig. 5e: demand by realised temperature at six times of day (one time, 25 December 2026).

The former panel e and the comparison within the month move to the new Supplementary Fig. 9; the
former Supplementary Fig. 9 becomes 10. Every edit names the passage it replaces; if one is
missing, nothing is written. Do not rerun.
"""

import hashlib
import shutil
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
LIVE = HERE.parent.parent / "revision"
OUT, DATA = HERE / "fig5_weather/out", HERE / "fig5_weather/data"
START = {"main.tex": "bab44cfb0863a370", "supplements.tex": "dd5da226677bb583"}

c = pd.read_csv(DATA / "temperature_response_contrasts.csv").query("days == 'all days'")
c = c.set_index(["group", "hour", "sd", "reference"]).sort_index()
t = pd.read_csv(DATA / "temperature_response.csv").query("days == 'all days'")
t = t.set_index(["group", "hour", "sd"])["mean"]


def signed(x):
    return f"{x:.1f}" if x >= 0 else f"$-{-x:.1f}$"


def gap(group, hour):
    r = c.loc[(group, hour, 2, 1.0)]
    join = " to " if r.lo95 < 0 else "--"
    return signed(r.difference_pp), signed(r.lo95) + join + signed(r.hi95)


early, acute = gap("All", 6), gap("Acute", 15)
inpatient, clinical = gap("Other inpatient", 15), gap("Other clinical", 15)
PARAGRAPH = (
    "Cold days and hot days are only the two ends of the temperature range. To determine at which "
    "temperature demand is lowest, we divided the range into steps of half a standard deviation "
    "and compared grid demand at six times of day (Fig.~\\ref{fig:realised}e). Demand was lowest "
    "on mild days about one standard deviation above the local mean (i.e., approximately "
    "16\\,$^\\circ$C), and not at the mean temperature. At 10:00, near the usual peak, mean demand "
    f"across all sites was {t['All', 10, 1]:.0f}\\% of mean weekday demand on these mild days, "
    f"{t['All', 10, -2]:.0f}\\% on cold days and {t['All', 10, 2]:.0f}\\% on hot days. The effect "
    "of heat depended strongly on the time of day. At 06:00, demand was almost the same on hot days "
    f"and on mild days (difference, {early[0]} percentage points; 95\\% CI, {early[1]}). At 15:00, "
    f"demand on hot days was higher by {acute[0]} percentage points at acute hospitals "
    f"({acute[1]}), by {inpatient[0]} at other inpatient sites ({inpatient[1]}) and by "
    f"{clinical[0]} at other clinical sites ({clinical[1]}). The differences were similar when we "
    "compared days in the same month. Heat can therefore also increase the afternoon demand of "
    "smaller sites, even if their mean demand for the complete day changes little. An analysis of "
    "daily means alone would not show this increase."
)

NUMBERS = (
    "\\DisplayNumber{fig:seasondistance}{9}",
    "\\DisplayNumber{fig:weatherseason}{9}\n\\DisplayNumber{fig:seasondistance}{10}",
)
CAPTION_E = (
    "\\newline\\textbf{e}, Demand at six times of day for the complete range of realised "
    "temperature. Each curve shows the half-hour that starts at the given time, in steps of half an "
    "s.d. The dashed line shows the mean temperature of each site. Demand was lowest on mild days, "
    "about one s.d. above the mean. In colder weather, it increased at all six times. In warmer "
    "weather, it increased most in the afternoon, and more at acute hospitals than at other sites. "
    "Like the curves in \\textbf{a--d}, these curves include the usual differences between winter "
    "and summer.\n"
    "\\newline Shaded areas in \\textbf{e} show 95\\% confidence intervals. Data cover June 2023 to "
    "May 2026."
)

MAIN = [
    NUMBERS,
    (
        "we compared only days in the same month and year (Fig.~\\ref{fig:realised}e). The",
        "we compared only days in the same month and year. The",
    ),
    ("\\panel{e}{weather_season}", "\\panel{e}{weather_response}"),
    (
        "On hot days, only acute hospitals had higher demand, and their peak",
        "On hot days, only acute hospitals had higher demand for most of the day, and their peak",
    ),
    (
        "only acute hospitals had a clear increase in grid demand. Compared",
        "only acute hospitals had a clear increase in the mean demand of the day. Compared",
    ),
    (
        "\n\nTo check if other weather variables are also important",
        "\n\n" + PARAGRAPH + "\n\nTo check if other weather variables are also important",
    ),
    (
        "in the original units in Supplementary Fig.~\\suppref{fig:weatherprofiles} and",
        "in the original units in Supplementary Figs.~\\suppref{fig:weatherprofiles} "
        "and~\\suppref{fig:weatherseason} and",
    ),
    (
        "We also calculated daily totals of realised precipitation.",
        "We also calculated daily totals of realised precipitation. For the curves at six times of "
        "day, we grouped the days in steps of half a standard deviation of realised temperature.",
    ),
]

SUPPLEMENT = [
    NUMBERS,
    (
        "The annual curves in Fig.~\\paperref{fig:realised}a--d include differences in weather and "
        "seasonal changes in demand. For Fig.~\\paperref{fig:realised}e, we fitted a regression of "
        "daily mean demand at each site. We used",
        "The annual curves in Fig.~\\paperref{fig:realised}a--e include differences in weather and "
        "seasonal changes in demand. For Supplementary Fig.~\\ref{fig:weatherseason}, we fitted "
        "regressions at each site, one for demand at each time of day and one for daily mean "
        "demand. We used",
    ),
    (
        "This comparison allows for the usual demand in that month and year.\n",
        "This comparison allows for the usual demand in that month and year. Groups were half a "
        "standard deviation wide for the times of day and one standard deviation wide for daily "
        "mean demand. All sites contributed to each group in Fig.~\\paperref{fig:realised}e, except "
        "one other clinical site without sufficient days in the hottest group.\n",
    ),
    (
        "\\label{fig:weatherprofiles}\n\\end{figure}\n",
        "\\label{fig:weatherprofiles}\n\\end{figure}\n\n"
        "\\begin{figure}[!ht]\n"
        "\\panelrow{\\panel{a}{weather_response_month}}\n"
        "\\panelrow{\\panel{b}{weather_season}}\n"
        "\\caption{\\textbf{Weekday demand and realised temperature within the same month.}\n"
        "\\newline\\textbf{a}, The curves of Fig.~\\paperref{fig:realised}e after adjustment for "
        "each month of each year. The increase in cold weather is smaller than before the "
        "adjustment, because demand in winter is also higher for other reasons. At 15:00, demand "
        "on hot days is still higher than on mild days in all three clinical groups. The curves "
        "show the adjusted difference from days near the local mean temperature, added to the mean "
        "demand on these days.\n"
        "\\newline\\textbf{b}, Difference in daily mean demand between cold days (left) or hot days "
        "(right) and days near the local mean temperature, as a percentage of mean weekday demand. "
        "Open symbols compare all days, so they include every difference between winter and summer. "
        "Filled symbols compare only days in the same month and year. On cold days, the filled "
        "symbols are lower but still above zero, which suggests that both season and temperature "
        "increase demand. On hot days, the two estimates are clearly above zero only at acute "
        "hospitals.\n"
        "\\newline Shaded areas and bars show 95\\% intervals from 1,999 draws of weights on 14-day "
        "blocks. Data cover June 2023 to May 2026.}\n"
        "\\label{fig:weatherseason}\n\\end{figure}\n",
    ),
]


def edit(name, changes):
    raw = (LIVE / name).read_bytes()
    assert hashlib.sha256(raw).hexdigest().startswith(START[name]), f"{name} has changed"
    s = raw.decode()
    for old, new in changes:
        assert s.count(old) == 1, (name, s.count(old), old[:80])
        s = s.replace(old, new)
    return s


def main():
    text = {
        "main.tex": edit("main.tex", MAIN),
        "supplements.tex": edit("supplements.tex", SUPPLEMENT),
    }
    a = (LIVE / "main.tex").read_text()
    start = a.index("\\newline\\textbf{e}, Difference in demand between cold days")
    end = a.index("Data cover June 2023 to May 2026.", start) + len(
        "Data cover June 2023 to May 2026."
    )
    old = a[start:end]
    assert text["main.tex"].count(old) == 1
    text["main.tex"] = text["main.tex"].replace(old, CAPTION_E)
    for name, s in text.items():
        (LIVE / name).write_text(s)
    for name in ("weather_temperature", "weather_response", "weather_response_month"):
        shutil.copyfile(OUT / f"{name}.pdf", LIVE / f"figures/{name}.pdf")
    print(PARAGRAPH)


if __name__ == "__main__":
    main()
