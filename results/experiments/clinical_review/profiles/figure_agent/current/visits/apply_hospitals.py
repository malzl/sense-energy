"""Figure 7c: electricity against visits across hospitals instead of snow, rain and wind. For FOLDER, run once.

    python apply_hospitals.py FOLDER      every anchor must occur exactly once, otherwise nothing is written
"""

import re
import shutil
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
folder = Path(sys.argv[1])
main, supp = ((folder / f).read_text() for f in ("main.tex", "supplements.tex"))


def swap(s, a, b):
    assert s.count(a) == 1, (s.count(a), a[:90])
    return s.replace(a, b)


i = main.index("On days with snowfall, demand was 5.5\\% higher")
j = main.index("\n\nWe next tested if earlier counts helped")
assert 0 < j - i < 900
main = (
    main[:i]
    + "On days with snowfall, demand was 5.5\\% higher (2.3--8.8\\%), but only 1.5\\% higher at the same realised temperature (0.1--2.9\\%). For visits, the intervals included zero on days with snowfall, heavy rain or strong wind. These intervals were wide because daily counts often changed together across England (Supplementary Results).\n\n"
    "Visits gave more information about differences between hospitals. Among 234 NHS areas, twice as many visits corresponded to about twice as much annual electricity use (Fig.~\\ref{fig:additions}c). This relation mostly reflected hospital size. Among areas with the same site type, floor area and CHP, the increase was only 8\\% (95\\% interval across trusts, 3--14\\%)."
    + main[j:]
)
blocks = [b for b in re.findall(r"\\begin\{figure\}.*?\\end\{figure\}", main, re.S) if "\\label{fig:additions}" in b]
assert len(blocks) == 1 and "{visits_conditions}" in blocks[0]
main = main.replace(blocks[0], "\\begin{figure}[p]\n\\captionsetup{skip=3pt}\n\\panelrow{\\panel{a}{fig3c_visits}}\n\\panelrow{\\includegraphics{figures/visits_day_key.pdf}}\n\\panelrow{\\panel{b}{visits_temperature}\\hfill\\panel{c}{visits_hospitals}}\n\\panelrow{\\includegraphics{figures/visits_pair_key.pdf}}\n" + (HERE / "caption.tex").read_text() + "\\label{fig:additions}\n\\end{figure}")
main = swap(
    main,
    "we used 470 NHS areas with a count on every day in 2024 (Supplementary Results).",
    "we used 470 NHS areas with a count on every day in 2024. For the comparison between hospitals, we used the 234 areas in which every site reported electricity use and floor area in the 2024/25 return~\\cite{eric24} (Supplementary Results).",
)

supp = swap(supp, "For Fig.~\\paperref{fig:additions}b,c, we compared demand", "For Fig.~\\paperref{fig:additions}b, we compared demand")
supp = swap(
    supp,
    "\n\nTo compare places on the same date, we also subtracted the mean of each date.",
    "\n\nWith 1\\,mm or more of snow in water equivalent, demand increased by 5.5\\% [2.3, 8.8] on 36 dates and visits by 4.4\\% [$-0.7$, 9.7] on 14 dates. With 10\\,mm or more of rain, the differences were 0.5\\% [$-0.5$, 1.6] and 1.9\\% [$-1.8$, 5.9]. With a daily mean wind speed of 8\\,m\\,s$^{-1}$ or more, they were 0.1\\% [$-1.5$, 1.8] and 4.8\\% [$-0.3$, 10.0]. At the same realised temperature, demand was 1.5\\% [0.1, 2.9] higher with snow, 1.9\\% [1.1, 2.6] with rain and 2.7\\% [1.2, 4.2] with strong wind. For visits, only the interval for strong wind excluded zero (5.3\\% [0.2, 10.8]).\n\nTo compare places on the same date, we also subtracted the mean of each date.",
)
supp = swap(
    supp,
    "On hot dates, this comparison uses only the differences in temperature between places.",
    "On hot dates, this comparison uses only the differences in temperature between places.\n\n"
    "For Fig.~\\paperref{fig:additions}c, we matched the 2024/25 estates return to the NHS areas by location. We kept 234 areas in 126 trusts in which every site reported electricity use and floor area. Electricity use includes output from CHP and excludes exports. We used mean visits on ordinary weekdays from January to November 2024. We regressed the logarithm of electricity use on the logarithm of visits. We then added the type of the largest site, the logarithm of floor area and its square, and CHP. Twice as many visits corresponded to 99\\% [92, 107] more electricity without these controls and 8.0\\% [2.5, 13.8] with them. With the 2025/26 return and 230 areas, the values were 99\\% [91, 106] and 6.1\\% [1.0, 11.7]. For the 165 areas with only one site in 2024/25, the value with controls was 7.9\\% [2.0, 14.2]. For the figure, we divided the areas into eight groups by visits. We calculated intervals from 1,999 sets of exponential weights for trusts.",
)
(folder / "main.tex").write_text(main)
(folder / "supplements.tex").write_text(supp)
for p in ("visits_hospitals", "visits_pair_key"):
    shutil.copy(HERE / f"out/{p}.pdf", folder / "figures" / f"{p}.pdf")
print("Figure 7c shows hospitals in", folder)
