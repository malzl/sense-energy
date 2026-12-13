"""Rebuild Figure 2 and Table 1 from the forecast files that exist, then both previews.

    CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4 nice -n 19 \\
        .venv/bin/python results/papers/advance_information_ncomms/figures/fig2_build.py

Steps, in order (each script also runs on its own): score every forecast file into
figures/fig2_scores/ (about 2 s per model and lead), draw the five panels, write ../table1.tex and
figures/fig2_numbers.json, and build preview_fig2.pdf and preview_table1.pdf with pdflatex in a
temporary folder (no auxiliary files stay in the paper folder). Reads forecasts only; writes only
inside the paper folder. Models still missing are listed at the end (fig2_numbers.json, "missing").
"""

import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

FIG = Path(__file__).resolve().parent
PAPER = FIG.parent
STEPS = [
    "fig2_scores.py",
    "fig2a_fan.py",
    "fig2b_lead.py",
    "fig2c_history.py",
    "fig2d_sites.py",
    "fig2e_reliability.py",
    "table1.py",
    "fig2_numbers.py",
]
PREVIEWS = ["preview_fig2.tex", "preview_table1.tex"]


def preview(name):
    with tempfile.TemporaryDirectory() as tmp:
        work = Path(tmp)
        for item in PAPER.glob("*.tex"):
            shutil.copyfile(item, work / item.name)
        (work / "figures").mkdir()
        for item in [*FIG.glob("fig2*.pdf"), FIG / "panels.tex"]:
            shutil.copyfile(item, work / "figures" / item.name)
        cmd = ["pdflatex", "-interaction=nonstopmode", "-halt-on-error", name]
        result = subprocess.run(cmd, cwd=work, capture_output=True, text=True)
        if result.returncode:
            sys.exit(result.stdout[-3000:])
        pdf = Path(name).with_suffix(".pdf").name
        shutil.copyfile(work / pdf, PAPER / pdf)
        for line in result.stdout.splitlines():
            if "Overfull" in line or "Float too large" in line:
                print(name, line)
        print("wrote", PAPER / pdf)


def main():
    for step in STEPS:
        print(f"== {step}", flush=True)
        subprocess.run([sys.executable, str(FIG / step)], check=True)
    for name in PREVIEWS:
        preview(name)


if __name__ == "__main__":
    main()
