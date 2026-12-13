"""Rebuild the revised manuscript from the source directory without changing the existing draft."""

import shutil
import subprocess
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent


def main():
    with tempfile.TemporaryDirectory() as folder:
        work = Path(folder)
        for file in [*HERE.glob("*.tex"), *HERE.glob("*.bib")]:
            shutil.copy(file, work)
        shutil.copytree(HERE / "figures", work / "figures")
        latex = ["pdflatex", "-interaction=nonstopmode", "-halt-on-error", "main.tex"]
        for cmd in (latex, ["bibtex", "main"], latex, latex, latex):
            run = subprocess.run(cmd, cwd=work, capture_output=True, text=True, errors="replace")
            if run.returncode:
                raise RuntimeError(run.stdout[-1700:])
        log = (work / "main.log").read_text(errors="replace")
        for line in log.splitlines():
            if (
                "Warning:" in line
                or "Overfull" in line
                or "undefined" in line
                or "Output written" in line
            ):
                print(line)
        if "undefined" in log:
            raise RuntimeError("Unresolved references")
        shutil.copy(work / "main.pdf", HERE / "main.pdf")


if __name__ == "__main__":
    main()
