"""Apply every change of the new Figures 3 and 4 to a folder that holds the article.

    .venv/bin/python results/experiments/clinical_review/profiles/figure_agent/current/integrate.py --folder FOLDER

Order: Fig. 3 part 1 (skipped if the article already has it), the TimeXer scores (part 2), Fig. 4 and
Supplementary Fig. 7. Copies the panels and adds the TimeXer rows to Supplementary Data 2 and 3.
All edits are prepared in memory first. If one passage is missing, nothing is written.
"""

import argparse
import shutil
import sys
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE / "fig3_benchmark"), str(HERE / "fig4_peaks")]
import revise as r3  # noqa: E402
import revise_fig4 as r4  # noqa: E402

DATA = {
    "supplementary_data_2.csv": "benchmark_added.csv",
    "supplementary_data_3.csv": "inputs_added.csv",
}


def documents(folder):
    text = {n: (folder / n).read_text() for n in ("main.tex", "supplements.tex", "references.bib")}
    if "\\DisplayNumber{tab:calendar}{2}" not in text["main.tex"]:
        text["main.tex"] = r3.main_part1(text["main.tex"])
        text["supplements.tex"] = r3.supplement_part1(text["supplements.tex"])
        text["references.bib"] = r3.bibliography(text["references.bib"])
    text["main.tex"] = r4.main_fig4(r3.main_part2(text["main.tex"]))
    text["supplements.tex"] = r4.supplement_fig4(r3.supplement_part2(text["supplements.tex"]))
    return text


def tables(folder):
    """Supplementary Data 2 and 3 with the TimeXer rows appended; existing rows stay as text."""
    out = {}
    for name, added in DATA.items():
        old = (folder / name).read_text()
        new = pd.read_csv(HERE / "fig3_benchmark/data" / added)
        columns = old.splitlines()[0].split(",")
        assert "TimeXer" not in old, f"{name} already holds TimeXer rows"
        missing = [c for c in columns if c not in new]
        assert not missing, (name, missing)
        rows = new[columns].to_csv(index=False, header=False, float_format="%.8g")
        out[name] = old.rstrip("\n") + "\n" + rows
    return out


def panels():
    out = {
        n: HERE / f"fig3_benchmark/out/{n}.pdf"
        for n in ("benchmark_crps", "benchmark_mae", "benchmark_placeholder")
    }
    return out | {n: HERE / f"fig4_peaks/out/{f}.pdf" for n, f in r4.PANELS.items()}


def apply(folder):
    files = documents(folder) | tables(folder)
    copies = panels()
    assert all(p.is_file() for p in copies.values())
    for name, text in files.items():
        (folder / name).write_text(text)
    for name, path in copies.items():
        shutil.copyfile(path, folder / f"figures/{name}.pdf")
    print(f"Applied to {folder}: {len(files)} files, {len(copies)} panels")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--folder", type=Path, required=True)
    apply(parser.parse_args().folder)
