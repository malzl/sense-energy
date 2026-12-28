"""Two edits of the article (one time, 22 December 2026, second evening round).

1. New Figure 3, geography of demand, after Figure 2; later figures move up by one.
2. The figure of forecast errors becomes 2 x 2: the panel with CRPS relative to mean demand
   against floor area is removed and the axis of the peak-variation panel explained.

    .venv/bin/python .../apply_geography_errors.py --folder FOLDER
"""

import argparse
import re
import shutil
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / "fig3_benchmark"))
from revise import between, swap  # noqa: E402

GEOGRAPHY = [
    "geography_sites",
    "geography_seasons",
    "geography_curves",
    "geography_adjusted",
    "geography_distance",
]
ERRORS = ["error_area", "peak_lead", "peak_variation", "peak_exceedance"]
ORDER = [
    "framework",
    "data",
    "geography",
    "benchmark",
    "errors",
    "realised",
    "sources",
    "additions",
]


def text(name):
    return (HERE / "captions" / name).read_text().strip() + "\n"


def renumber(tex):
    for i, name in enumerate(ORDER, 1):
        line = f"\\DisplayNumber{{fig:{name}}}"
        if name == "geography":
            tex = swap(
                tex,
                "\\DisplayNumber{fig:benchmark}",
                f"{line}{{{i}}}\n\\DisplayNumber{{fig:benchmark}}",
            )
        else:
            tex, n = re.subn(re.escape(line) + r"\{\d\}", lambda _, s=f"{line}{{{i}}}": s, tex)
            assert n == 1, name
    return tex


def letters(tex, moves):
    """Rename panels of the error figure in cross-references."""
    for old, new, count in moves:
        for ref in ("ref", "paperref"):
            a = f"\\{ref}{{fig:errors}}{old}"
            count -= tex.count(a)
            tex = tex.replace(a, f"\\{ref}{{fig:errors}}@{new}")
        assert count == 0, (old, count)
    return tex.replace("fig:errors}@", "fig:errors}")


def main_text(tex):
    tex = renumber(tex)
    # Geography: panel references and one paragraph on seasons and distance.
    tex = swap(
        tex,
        "cooler than the 26 southernmost sites and drew",
        "cooler than the 26 southernmost sites (Fig.~\\ref{fig:geography}a,b) and drew",
    )
    tex = swap(
        tex,
        "($-80$ to 118, Supplementary Data~4).",
        "($-80$ to 118, Fig.~\\ref{fig:geography}d and Supplementary Data~4).",
    )
    old = "After weather adjustment the shares were 1.0\\% and 2.7\\%, respectively (Supplementary Results).\n"
    figure = (
        "\\begin{figure}[p]\n\\captionsetup{skip=3pt}\n"
        "\\panelrow{\\panel{a}{geography_sites}\\hfill\\panel{b}{geography_seasons}}\n"
        "\\panelrow{\\panel{c}{geography_curves}}\n"
        "\\panelrow{\\panel{d}{geography_adjusted}\\hfill\\panel{e}{geography_distance}}\n"
        + text("fig_geography.tex")
        + "\\label{fig:geography}\n\\end{figure}\n"
    )
    tex = swap(
        tex,
        old,
        "After weather adjustment the shares were 1.0\\% and 2.7\\%, respectively (Fig.~\\ref{fig:geography}c and Supplementary Results).\n\n"
        "Temperature varied with distance more clearly than demand did. After removing the calendar, the mean correlation of daily "
        "temperature was 0.995 for sites less than 50\\,km apart and 0.876 for sites at least 200\\,km apart. For daily demand it was "
        "0.17 and 0.18, and 0.08 and 0.07 once we had also removed local weather (Fig.~\\ref{fig:geography}e).\n\n"
        + figure,
    )
    # Forecast errors.
    tex = swap(
        tex,
        "was 0.89. It fell to $-0.22$ when we expressed CRPS relative to each site's mean demand (Fig.~\\ref{fig:errors}a,b).",
        "was 0.89 (Fig.~\\ref{fig:errors}a). It fell to $-0.22$ when we expressed CRPS relative to each site's mean demand.",
    )
    tex = swap(
        tex,
        "at sites where the peak had already varied most from one weekday to the next. The rank correlation between this earlier variation and CRPS was 0.77",
        "at sites where the daily peak had already varied most. We measured this earlier variation as the standard deviation of past weekday peaks, as a percentage of their mean. Its rank correlation with CRPS was 0.77",
    )
    tex = letters(tex, (("c", "b", 1), ("d", "c", 2), ("e", "d", 2)))
    rows = (
        "\\panelrow{\\panel{a}{error_area}\\hfill\\panel{b}{peak_lead}}\n"
        "\\panelrow{\\panel{c}{peak_variation}\\hfill\\panel{d}{peak_exceedance}}\n"
    )
    return between(
        tex,
        "\\panelrow{\\panel{a}{fig5a_kw}\\hfill\\panel{b}{fig5b_pct}}\n",
        "\\label{fig:errors}",
        rows + text("fig_errors_2x2.tex"),
    )


def apply(folder):
    main, extra = (folder / "main.tex").read_text(), (folder / "supplements.tex").read_text()
    main = main_text(main)
    extra = letters(renumber(extra), (("c,d", "b,c", 1), ("e", "d", 1)))
    assert "fig5b_pct" not in main + extra and "@" not in "".join(
        re.findall(r"fig:errors\}.", main + extra)
    )
    (folder / "main.tex").write_text(main)
    (folder / "supplements.tex").write_text(extra)
    for names, source in ((GEOGRAPHY, HERE / "geography/out"), (ERRORS, HERE / "out_2x2")):
        for n in names:
            shutil.copyfile(source / f"{n}.pdf", folder / f"figures/{n}.pdf")
    print(f"Updated {folder}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--folder", type=Path, required=True)
    apply(parser.parse_args().folder)
