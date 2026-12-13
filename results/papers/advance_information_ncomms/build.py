"""Build main.pdf of the advance-information draft (SENSE paper one, v2) (pdfLaTeX, BibTeX, two more passes).

    python results/papers/advance_information_ncomms/build.py

The build runs in a temporary copy, so no auxiliary files stay in the paper folder. Figure panels
come from figures/*.pdf; redraw a panel with its own script (figures/figNx_<name>.py).
"""

import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent


def main():
    with tempfile.TemporaryDirectory() as tmp:
        work = Path(tmp)
        for item in [*HERE.glob("*.tex"), *HERE.glob("*.bib")]:
            shutil.copyfile(item, work / item.name)
        (work / "figures").mkdir()
        for item in [*(HERE / "figures").glob("*.pdf"), HERE / "figures/panels.tex"]:
            shutil.copyfile(item, work / "figures" / item.name)
        latex = ["pdflatex", "-interaction=nonstopmode", "-halt-on-error", "main.tex"]
        steps = [latex, ["bibtex", "main"], latex, latex]
        for cmd in steps:
            result = subprocess.run(cmd, cwd=work, capture_output=True, text=True)
            if result.returncode and cmd[0] == "pdflatex":
                sys.exit(result.stdout[-3000:])
        log = (work / "main.log").read_text(errors="replace")
        for line in log.splitlines():
            if "undefined" in line.lower() and ("Citation" in line or "Reference" in line):
                print(line)
        shutil.copyfile(work / "main.pdf", HERE / "main.pdf")
        print("wrote", HERE / "main.pdf")


if __name__ == "__main__":
    main()
