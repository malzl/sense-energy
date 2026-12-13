"""Compile figure pages of the focused draft with the redrawn panels, for checking.

Usage (from the repository root):
    .venv/bin/python results/papers/clinical_forecasting/focused/figure_code/preview.py fig1_float fig_seasons

For each float name, the page is set with the draft's own preamble (``focused/main.tex``), the
Nature-layout ``panels.tex`` of this folder (natural-size panels), the redrawn panels in ``out/``
(the draft's old panel where no redrawn one exists yet) and the caption float from
``captions/<float>.tex`` if present, else the draft's ``focused/<float>.tex``.
Writes ``preview/<float>.pdf`` and ``preview/<float>.png`` (150 dpi page). Reads the draft, writes
nothing there.
"""

import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
FOCUSED = HERE.parent
OUT = HERE / "out"
PREVIEW = HERE / "preview"
FLOATS = [
    "fig1_float",
    "fig_seasons",
    "fig2_float",
    "fig_covariates",
    "fig_trusts",
    "supplement_figures",
]


def preamble() -> str:
    tex = (FOCUSED / "main.tex").read_text()
    head = tex.split(r"\begin{document}")[0]
    return head.replace(r"\input{figures/panels}", r"\input{panels}")


def main(names):
    PREVIEW.mkdir(exist_ok=True)
    for name in names:
        src = HERE / "captions" / f"{name}.tex"
        if not src.exists():
            src = FOCUSED / f"{name}.tex"
        with tempfile.TemporaryDirectory() as d:
            work = Path(d)
            (work / "figures").mkdir()
            for f in (FOCUSED / "figures").glob("*.pdf"):
                shutil.copy(f, work / "figures")
            for f in OUT.glob("*.pdf"):
                shutil.copy(f, work / "figures")  # redrawn panels replace the old ones
            shutil.copy(HERE / "panels.tex", work / "panels.tex")
            body = src.read_text()
            body = body.replace(r"\begin{figure}[p]", r"\begin{figure}[h!]")
            doc = preamble() + "\\begin{document}\n" + body + "\n\\end{document}\n"
            (work / "page.tex").write_text(doc)
            run = subprocess.run(
                ["pdflatex", "-interaction=nonstopmode", "page.tex"],
                cwd=work,
                capture_output=True,
                text=True,
                errors="replace",
            )
            log = (
                (work / "page.log").read_text(errors="replace")
                if (work / "page.log").exists()
                else run.stdout
            )
            for line in log.splitlines():
                if re.search(r"Overfull|Underfull \\hbox|Error|missing panel|not found", line):
                    print(f"{name}: {line}")
            if not (work / "page.pdf").exists():
                print(run.stdout[-2000:])
                raise SystemExit(f"{name}: no PDF")
            shutil.copy(work / "page.pdf", PREVIEW / f"{name}.pdf")
            subprocess.run(
                [
                    "gs",
                    "-q",
                    "-dNOPAUSE",
                    "-dBATCH",
                    "-sDEVICE=png16m",
                    "-r150",
                    "-dFirstPage=1",
                    "-dLastPage=1",
                    f"-sOutputFile={PREVIEW / name}.png",
                    str(PREVIEW / f"{name}.pdf"),
                ],
                check=True,
            )
            print(f"wrote {PREVIEW / name}.pdf and .png")


if __name__ == "__main__":
    main(sys.argv[1:] or FLOATS[:5])
