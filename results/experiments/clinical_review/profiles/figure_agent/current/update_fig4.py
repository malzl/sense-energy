"""Replace Fig. 4c and 4d in an article that already has the first version of both.

    .venv/bin/python results/experiments/clinical_review/profiles/figure_agent/current/update_fig4.py --folder FOLDER

The user found the site map (c) and the ratio plot (d) too complicated. Now c has one line per
service group and d shows one example week at two hospitals. The comparison of half-hours with the
daily maximum moves from the Results to the supplement. Every edit names the passage it replaces;
if one is missing, nothing is written.
"""

import argparse
import shutil
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / "fig3_benchmark"))
from revise import between, swap  # noqa: E402

PANELS = ["errors_lead", "errors_examples"]


def main_text(tex):
    with np.load(HERE / "fig4_peaks/private/examples.npz") as f:
        w = f["width"][:, [0, 6]]
        assert str(f["issue"]) == "2025-08-04T16:30"
    tex = swap(
        tex,
        "\\panelrow{\\panel{c}{errors_map}\\hfill\\panel{d}{errors_growth}}",
        "\\panelrow{\\panel{c}{errors_lead}\\hfill\\panel{d}{errors_examples}}",
    )
    new = (HERE / "captions/fig4_simple_cd.tex").read_text().strip() + "\n"
    tex = between(
        tex,
        "\\newline\\textbf{c}, Upper-weighted CRPS of the same forecasts for each three-hour",
        "\\label{fig:errors}",
        new,
    )
    tex = swap(
        tex,
        "1.30 at other clinical sites (1.25--1.38). On every lead day, scores were higher during the working day than at night (Fig.~\\ref{fig:errors}c).",
        "1.30 at other clinical sites (1.25--1.38, Fig.~\\ref{fig:errors}c).",
    )
    old = "(rank correlation 0.60, Supplementary Fig.~\\suppref{fig:leads}a,b)."
    tex = swap(
        tex,
        old,
        old
        + "\n\nFigure~\\ref{fig:errors}d shows the same week at two acute hospitals. At the hospital "
        "reporting CHP units, demand from the grid changed abruptly on several days. The central 80\\% "
        f"interval widened from {w[0, 0]:.0f}\\% of mean demand on day 1 to {w[0, 1]:.0f}\\% on day 7. At "
        f"the hospital reporting none, demand followed a regular daily pattern and the interval widened "
        f"from {w[1, 0]:.0f}\\% to {w[1, 1]:.0f}\\%. Without half-hourly records of generator output, we "
        "could not test whether changes in generation caused these errors.",
    )
    start = tex.index(
        "We also forecast the daily maximum directly. From the first to the sixth full"
    )
    end = tex.index("\n", start)
    moved = tex[start:end]
    tex = tex[:start] + tex[end:].lstrip("\n")
    head = "For the seven-day forecasts, we applied the same head to each full calendar date after issue, using meter history alone"
    tex = swap(tex, head + ".", head + " (Supplementary Results).")
    return tex, moved


def supplement(tex, moved):
    moved = swap(
        moved,
        " and 1.29 for the maximum (1.19--1.43, Fig.~\\ref{fig:errors}d).",
        " and 1.29 for the maximum (1.19--1.43).",
    )
    assert "\\ref" not in moved
    old = "For the comparison of half-hours and daily peaks (Fig.~\\paperref{fig:errors}d), both scores covered"
    tex = swap(tex, old, moved + "\n\nBoth scores covered")
    head = "\\subsection{Illustrative forecasts and weather inputs}\n"
    i = tex.index(head) + len(head)
    rule = (
        "\nFor Fig.~\\paperref{fig:errors}d we took one acute hospital reporting combined heat and power "
        "units and one reporting none. In each group we chose the site whose increase in CRPS from day 1 "
        "to day 7 was closest to the group mean. We ranked the weekly CRPS of every issue at each "
        "hospital and chose the complete week whose ranks were closest to the median at both. The "
        "forecast issued on 4 August 2025 ranked at the 51st and 52nd percentiles.\n"
    )
    assert tex.count(head) == 1
    return tex[:i] + rule + tex[i:]


def apply(folder):
    main, extra = (folder / "main.tex").read_text(), (folder / "supplements.tex").read_text()
    main, moved = main_text(main)
    extra = supplement(extra, moved)
    (folder / "main.tex").write_text(main)
    (folder / "supplements.tex").write_text(extra)
    for n in PANELS:
        shutil.copyfile(HERE / f"fig4_peaks/out/{n}.pdf", folder / f"figures/{n}.pdf")
    print(f"Updated Figure 4 in {folder}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--folder", type=Path, required=True)
    apply(parser.parse_args().folder)
