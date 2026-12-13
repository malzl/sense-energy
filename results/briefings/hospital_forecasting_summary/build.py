"""Rebuild the 20-slide summary PDF and its portable Beamer source archive.

Figures and value files come from this folder first, then from the full deck in
../hospital_forecasting_deck. The archive holds flat copies of both, so it builds offline with
two pdfLaTeX passes. Use --redraw to redraw this folder's own figures (figures_summary.py); the
full deck's figures come from its own build (../hospital_forecasting_deck/build.py --redraw).
"""

import argparse
import re
import shutil
import subprocess
import sys
import tempfile
import zipfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
MAIN = HERE.parent / "hospital_forecasting_deck"
SLIDES = HERE / "hospital_forecasting_summary.tex"


def locate(relative):
    """The file in this folder, else in the full deck's folder, else None."""
    for base in (HERE, MAIN):
        if (base / relative).exists():
            return base / relative
    return None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--redraw", action="store_true", help="Redraw this folder's figures.")
    if parser.parse_args().redraw:
        subprocess.run([sys.executable, HERE / "figures_summary.py"], cwd=HERE, check=True)

    source = SLIDES.read_text()
    names = re.findall(r"\\fig\{[^}]*\}\{[^}]*\}\{([^}]*)\}", source)
    charts = [f"figures/{n}.pdf" for n in dict.fromkeys(names)]
    required = re.findall(r"\\input\{([^}]*\.tex)\}", source)
    optional = re.findall(r"\\InputIfFileExists\{([^}]*\.tex)\}", source)
    missing = [n for n in [*charts, *required] if locate(n) is None]
    if missing:
        raise FileNotFoundError("Missing slide inputs: " + ", ".join(missing))
    files = {n: locate(n) for n in [*charts, *required, *optional] if locate(n) is not None}
    with tempfile.TemporaryDirectory(dir=HERE) as tmp:
        work = Path(tmp)
        shutil.copyfile(SLIDES, work / SLIDES.name)
        for relative, path in files.items():
            target = work / relative
            target.parent.mkdir(exist_ok=True)
            shutil.copyfile(path, target)
        for _ in range(2):
            cmd = ["pdflatex", "-interaction=nonstopmode", "-halt-on-error", SLIDES.name]
            result = subprocess.run(cmd, cwd=work, capture_output=True, text=True)
            if result.returncode:
                raise RuntimeError(result.stdout[-3500:])
        pdf_name = SLIDES.with_suffix(".pdf").name
        zip_name = "hospital_forecasting_summary_source.zip"
        with zipfile.ZipFile(work / zip_name, "w", zipfile.ZIP_DEFLATED) as archive:
            archive.write(work / SLIDES.name, SLIDES.name)
            for relative in files:
                archive.write(work / relative, relative)
        for name in (pdf_name, zip_name):
            (work / name).replace(HERE / name)
    print(
        "wrote",
        pdf_name,
        "with",
        len(charts),
        "figures and",
        len(files) - len(charts),
        "value files",
    )


if __name__ == "__main__":
    main()
