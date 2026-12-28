"""Put the four-panel Figure 7 into FOLDER (main.tex, supplements.tex, figures/).

    python apply_visits.py FOLDER

Used for the page proof on a copy. The wording around the citations is a suggestion for the paper agent.
"""

import re
import shutil
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
folder = Path(sys.argv[1])
PANELS = ("visits_day_key", "visits_weather", "visits_months", "visits_forecasts")
MAIN = [
    ("respectively (Fig.~\\ref{fig:additions}a,b).", "respectively. Figure~\\ref{fig:additions}a shows one fortnight."),
    ("while demand changed little from November (Fig.~\\ref{fig:additions}c).", "while demand changed little from November."),
    ("after further adjustment for realised weather.", "after further adjustment for realised weather. When the realised temperature fell below 0\\,$^\\circ$C, the median difference from comparable days was 4.5\\% for demand and 0.4\\% for visits (Fig.~\\ref{fig:additions}b)."),
    ("but only one improved in both.", "but only one improved in both (Fig.~\\ref{fig:additions}c)."),
    ("0.202 for Chronos-3 Large. Most of this", "0.202 for Chronos-3 Large (Fig.~\\ref{fig:additions}d). Most of this"),
]
SUPP = [
    ("Panels b and c of Fig.~\\paperref{fig:additions} cover dates in 2024 with", "The comparisons of visits and demand cover dates in 2024 with"),
    ("Of 7,691 complete site-days in Fig.~\\paperref{fig:additions}b, 7,666 had", "Of 7,691 complete site-days, 7,666 had"),
]


def swap(name, pairs, block=False):
    s = (folder / name).read_text()
    if block:
        figures = [b for b in re.findall(r"\\begin\{figure\}.*?\\end\{figure\}", s, re.S) if "\\label{fig:additions}" in b]
        assert len(figures) == 1
        rows = (
            "\\captionsetup{skip=3pt}\n\\panelrow{\\panel{a}{fig3c_visits}}\n\\panelrow{\\includegraphics{figures/visits_day_key.pdf}}\n"
            "\\panelrow{\\panel{b}{visits_weather}\\hfill\\panel{c}{visits_months}}\n\\panelrow{\\panel{d}{visits_forecasts}}\n"
        )
        s = s.replace(figures[0], "\\begin{figure}[p]\n" + rows + (HERE / "caption.tex").read_text() + "\\label{fig:additions}\n\\end{figure}")
    for a, b in pairs:
        assert s.count(a) == 1, (name, s.count(a), a)
        s = s.replace(a, b)
    return s


main, supp = swap("main.tex", MAIN, block=True), swap("supplements.tex", SUPP)
(folder / "main.tex").write_text(main)
(folder / "supplements.tex").write_text(supp)
for p in PANELS:
    shutil.copy(HERE / f"out/{p}.pdf", folder / "figures" / f"{p}.pdf")
print("four-panel Figure 7 in", folder)
