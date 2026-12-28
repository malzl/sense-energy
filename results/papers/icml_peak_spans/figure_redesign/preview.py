"""Build a design proof from the figure kit without changing the manuscript or original charts."""

import os
import re
import shutil
import subprocess
import sys
import tempfile
import zipfile
from pathlib import Path

import pandas as pd
from pypdf import PdfReader

ROOT = Path(__file__).resolve().parent
DESIGN = ROOT / "redraw"
FIGURES = ("windows", "hospital", "coverage", "comparisons", "compatibility", "runtime")
SCRIPTS = ("figures.py", "hospital_figure.py", "contrasts.py", "compatibility_figure.py")


def embedded_fonts(doc):
    seen = set()
    fonts = set()

    def check(resources):
        obj = resources.get_object()
        if "/Font" in obj:
            for ref in obj["/Font"].values():
                font = ref.get_object()
                if font["/Subtype"] != "/Type1" or not any(
                    k in font["/FontDescriptor"] for k in ("/FontFile", "/FontFile3")
                ):
                    raise ValueError(f"Check font embedding for {font.get('/BaseFont')}")
                fonts.add(str(font["/BaseFont"]))
        if "/XObject" in obj:
            for ref in obj["/XObject"].values():
                target = ref.get_object()
                if ref.idnum not in seen and "/Resources" in target:
                    seen.add(ref.idnum)
                    check(target["/Resources"])

    for page in doc.pages:
        check(page["/Resources"])
    return fonts


def preview(tmp):
    work = tmp / "redraw"
    paper = tmp / "paper"
    shutil.copytree(DESIGN, work, ignore=shutil.ignore_patterns("plots", "local", "__pycache__"))
    with zipfile.ZipFile(ROOT / "icml2027_source.zip") as z:
        z.extractall(paper)
    env = dict(
        os.environ, MPLBACKEND="Agg", MPLCONFIGDIR=str(tmp / "mpl"), PYTHONDONTWRITEBYTECODE="1"
    )

    def run(cwd, args):
        result = subprocess.run(
            args, cwd=cwd, env=env, text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT
        )
        if result.returncode:
            print(result.stdout[-3500:])
            result.check_returncode()

    for script in SCRIPTS:
        run(work, [sys.executable, "-B", script])
    with zipfile.ZipFile(ROOT / "reproduction.zip") as baseline:
        for csv in sorted((work / "summaries").glob("*.csv")):
            key = "results/experiments/icml_spans/summaries/" + csv.name
            with baseline.open(key) as original:
                pd.testing.assert_frame_equal(
                    pd.read_csv(csv),
                    pd.read_csv(original),
                    check_dtype=False,
                    check_exact=False,
                    rtol=1e-10,
                    atol=1e-10,
                    obj=csv.name,
                )
    run(work, ["bash", "embed_figures.sh", str(paper / "figures")])
    for name in FIGURES:
        if not (work / "plots" / (name + ".png")).is_file():
            raise ValueError(f"Missing preview for {name}")
        chart = PdfReader(paper / "figures" / (name + ".pdf"))
        if len(chart.pages) != 1 or not embedded_fonts(chart):
            raise ValueError(f"Check PDF output for {name}")
    latex = [
        "pdflatex",
        "-no-shell-escape",
        "-interaction=nonstopmode",
        "-halt-on-error",
        "main.tex",
    ]
    for args in [latex, ["bibtex", "main"], latex, latex]:
        run(paper, args)
    errors = [
        line
        for line in (paper / "main.log").read_text(errors="replace").splitlines()
        if "Overfull" in line or "undefined" in line.lower() and "Warning" in line
    ]
    if errors:
        raise ValueError("\n".join(errors))
    doc = PdfReader(paper / "main.pdf")
    if doc.metadata.title != PdfReader(ROOT / "main.pdf").metadata.title:
        raise ValueError("Check manuscript title")
    if doc.metadata.author != "Anonymous Authors":
        raise ValueError("Check PDF author field")
    fonts = embedded_fonts(doc)
    aux = (paper / "main.aux").read_text()
    positions = dict(re.findall(r"\\newlabel\{fig:[^}]+\}\{\{(\d+)\}\{(\d+)\}", aux))
    if set(positions) != {str(j) for j in range(1, 7)}:
        raise ValueError(f"Figure references changed: {positions}")
    last = next(i + 1 for i, pg in enumerate(doc.pages) if "Impact Statement" in pg.extract_text())
    if last > 8:
        # The impact statement is exempt. A page break can still be legitimate.
        print("Review page 8 manually to confirm where the conclusion ends.")
    dest = ROOT / "proof"
    dest.mkdir(exist_ok=True)
    for folder in ("figures", "previews"):
        (dest / folder).mkdir(exist_ok=True)
    shutil.copyfile(paper / "main.pdf", dest / "main.pdf")
    for name in FIGURES:
        shutil.copyfile(paper / "figures" / (name + ".pdf"), dest / "figures" / (name + ".pdf"))
        shutil.copyfile(work / "plots" / (name + ".png"), dest / "previews" / (name + ".png"))
    print(f"Draft in {dest}. {len(doc.pages)} pages, {len(fonts)} embedded Type 1 fonts.")
    print("Figure pages:", positions, "Impact statement begins on page", last)
    print("Source CSVs agree. Check the marks, scales, manuscript layout and labels visually.")


if __name__ == "__main__":
    with tempfile.TemporaryDirectory(prefix="icml-figure-proof-") as directory:
        preview(Path(directory))
