"""Three-panel Figure 7 (week; temperature; snow, rain and wind) with its text, for FOLDER (main.tex, supplements.tex, figures/).

    python apply_weather.py FOLDER      run once; every anchor must occur exactly once, otherwise nothing is written
"""

import re
import shutil
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
folder = Path(sys.argv[1])
D = "\\,$^\\circ$C"
main, supp = ((folder / f).read_text() for f in ("main.tex", "supplements.tex"))


def swap(s, a, b):
    assert s.count(a) == 1, (s.count(a), a[:90])
    return s.replace(a, b)


main = swap(main, "\\subsection{Earlier visit counts rarely improved forecasts at the same sites in both months}", "\\subsection{Demand increased on cold and hot days, but visits showed no clear change}")
main = swap(main, "\n\nAdjustment for realised weather made little further", " Adjustment for realised weather made little further")
i = main.index(" On days with a realised minimum temperature below freezing, demand increased more than visits.")
j = main.index("\n\nWe next tested if earlier counts helped")
main = main[:i] + f"""

Demand and visits also differed in cold and hot weather. We compared demand at the 77 sites and visits in 470 NHS areas with their values at the same place, in the same month and on the same weekday. When the realised daily mean temperature was below 0{D}, demand was 19\\% higher than at 12--15{D} (95\\% confidence interval, 17--22\\%). Above 21{D}, it was 10\\% higher (9--12\\%). For visits, the intervals included zero at all temperatures (Fig.~\\ref{{fig:additions}}b).

On days with snowfall, demand was 5.5\\% higher (2.3--8.8\\%). At the same realised temperature, this difference decreased to 1.5\\% (0.1--2.9\\%). For visits, the intervals included zero on days with snowfall, heavy rain or strong wind (Fig.~\\ref{{fig:additions}}c). These intervals were wide because daily counts often changed together across England. When we compared areas on the same date, visits increased by 0.2\\% for each degree below 12{D} ($-0.03$ to 0.46\\%). Demand increased by 1.1\\% (0.8--1.3\\%).""" + main[j:]
i = main.index(" We could compare months at 30 sites. Only four had")
j = main.index("\n\nFor LightGBM, we kept the calendar and temperature forecast and tested three other")
main = main[:i] + " Few sites had lower CRPS in both months. On days with a subzero temperature forecast, the direction of the mean change differed between LightGBM and Chronos-3 Large (Supplementary Tables~\\suppref{tab:visitgroups} and~\\suppref{tab:visitweather})." + main[j:]
blocks = [b for b in re.findall(r"\\begin\{figure\}.*?\\end\{figure\}", main, re.S) if "\\label{fig:additions}" in b]
assert len(blocks) == 1
main = main.replace(blocks[0], "\\begin{figure}[p]\n\\captionsetup{skip=3pt}\n\\panelrow{\\panel{a}{fig3c_visits}}\n\\panelrow{\\includegraphics{figures/visits_day_key.pdf}}\n\\panelrow{\\panel{b}{visits_temperature}\\hfill\\panel{c}{visits_conditions}}\n\\panelrow{\\includegraphics{figures/visits_weather_key.pdf}}\n" + (HERE / "caption.tex").read_text() + "\\label{fig:additions}\n\\end{figure}")
main = swap(main, "We tested the effect of earlier counts on forecast accuracy separately at 31 sites (Method details).", "For the comparison with realised weather, we used 470 NHS areas with a count on every day in 2024 (Supplementary Results). We tested the effect of earlier counts on forecast accuracy separately at 31 sites (Method details).")

i = supp.index("For Fig.~\\paperref{fig:additions}b, we divided each series by its site mean on matched days.")
j = supp.index("\n\nWe subtracted the water equivalent of snowfall from total realised precipitation in ERA5")
supp = supp[:i] + f"""For Fig.~\\paperref{{fig:additions}}b,c, we compared demand at the 77 sites from 1 June 2023 to 8 May 2026 with visits in 470 NHS areas in 2024. These areas had a count on all 366 days and a median of 50 or more visits per day. We excluded bank holidays and 24--31 December. We used realised weather at the nearest ERA5 grid point. From the logarithm of each daily total, we subtracted the mean for the same place, year, month and weekday. We then used least squares to estimate the difference for each interval of realised daily mean temperature or for each condition. The confidence intervals allow for weather that many places share on one date and for dependence over 14 days.

We also estimated the change for each degree of realised daily mean temperature. Demand increased by 1.4\\% [1.3, 1.5] for each degree below 12{D} and by 2.3\\% [2.1, 2.6] for each degree above 18{D}. In 2024 alone, the increases were 1.3\\% [1.1, 1.5] and 2.2\\% [1.7, 2.7]. For visits, the changes were 0.2\\% [$-0.6$, 1.1] and 0.2\\% [$-2.2$, 2.6].

To compare places on the same date, we also subtracted the mean of each date. For each degree below 12{D}, visits increased by 0.2\\% [$-0.03$, 0.46] and demand by 1.1\\% [0.8, 1.3]. For each degree above 18{D}, both intervals included zero (0.1\\% [$-0.2$, 0.5] for visits and 0.0\\% [$-0.6$, 0.5] for demand). On hot dates, this comparison uses only the differences in temperature between places.""" + supp[j:]
supp = swap(supp, " count sites by target month (Fig.~\\paperref{fig:additions}c).", " count sites by target month.")
supp = swap(supp, "For Fig.~\\paperref{fig:additions}d, we used the local ECMWF control forecast", "We used the local ECMWF control forecast")
assert not re.search(r"fig:additions\}(d|c[^}]{0,3} *\))", main.split("\\label{fig:additions}")[1])
(folder / "main.tex").write_text(main)
(folder / "supplements.tex").write_text(supp)
for p in ("visits_temperature", "visits_conditions", "visits_weather_key", "visits_day_key"):
    shutil.copy(HERE / f"out/{p}.pdf", folder / "figures" / f"{p}.pdf")
print("three-panel Figure 7 in", folder)
