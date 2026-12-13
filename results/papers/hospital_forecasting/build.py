"""Rebuild the forecasting manuscript and its editable source archive."""

import shutil
import subprocess
import tempfile
import zipfile
from pathlib import Path

PAPER = Path(__file__).resolve().parent
SOURCES = (
    "README.md",
    "build.py",
    "*.tex",
    "*.bib",
    "*.csv",
    "figures/*.py",
    "figures/*.pdf",
    "revision/*.csv",
    "revision/*.py",
    "revision/*.tex",
)


def main():
    source_paths = sorted(p.relative_to(PAPER) for pattern in SOURCES for p in PAPER.glob(pattern))
    tex = ["pdflatex", "-interaction=nonstopmode", "-halt-on-error", "-file-line-error", "main.tex"]
    with tempfile.TemporaryDirectory(dir=PAPER) as tmp:
        work = Path(tmp)
        for path in source_paths:
            (work / path).parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(PAPER / path, work / path)
        for command in [tex, ["bibtex", "main"], tex, tex]:
            result = subprocess.run(command, cwd=work, capture_output=True, text=True)
            if result.returncode:
                raise RuntimeError(result.stdout[-4000:] + result.stderr[-4000:])
        with zipfile.ZipFile(work / "manuscript_source.zip", "w", zipfile.ZIP_DEFLATED) as archive:
            for path in [*source_paths, Path("main.bbl")]:
                archive.write(work / path, path)
        for name in ("main.pdf", "main.bbl", "manuscript_source.zip"):
            (work / name).replace(PAPER / name)


if __name__ == "__main__":
    main()
