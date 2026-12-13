"""Rebuild Figure 4 from the frozen result files, then its preview.

    OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2 nice -n 19 \\
        .venv/bin/python results/papers/advance_information_ncomms/figures/fig4_build.py

Steps, in order (each script also runs on its own): draw the four panels, write
figures/fig4_numbers.json, and build preview_fig4.pdf with pdflatex in a temporary folder (no
auxiliary files stay in the paper folder). Reads only results/experiments/hospital_forecast_v2
({advance, visits, warning}) and the audit's visit tables; writes only inside the paper folder.
Rerun after warning.py or visits_by_trust.py writes new files: panel c and d pick up every model
in warning/summary.json (fig4_numbers.json, "models_missing", lists the ones still absent).
"""

import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

FIG = Path(__file__).resolve().parent
PAPER = FIG.parent
STEPS = [
    "fig4a_holiday_transfer.py",
    "fig4b_visit_transfer.py",
    "fig4c_warning.py",
    "fig4d_warning_misses.py",
    "fig4_numbers.py",
]
PREVIEW = "preview_fig4.tex"


def preview(name):
    with tempfile.TemporaryDirectory() as tmp:
        work = Path(tmp)
        for item in PAPER.glob("*.tex"):
            shutil.copyfile(item, work / item.name)
        (work / "figures").mkdir()
        for item in [*FIG.glob("fig4*.pdf"), FIG / "panels.tex"]:
            shutil.copyfile(item, work / "figures" / item.name)
        cmd = ["pdflatex", "-interaction=nonstopmode", "-halt-on-error", name]
        result = subprocess.run(cmd, cwd=work, capture_output=True, text=True)
        if result.returncode:
            sys.exit(result.stdout[-3000:])
        pdf = Path(name).with_suffix(".pdf").name
        shutil.copyfile(work / pdf, PAPER / pdf)
        for line in result.stdout.splitlines():
            if "Overfull" in line or "Float too large" in line or "missing panel" in line:
                print(name, line)
        print("wrote", PAPER / pdf)


def main():
    for step in STEPS:
        print(f"== {step}", flush=True)
        subprocess.run([sys.executable, str(FIG / step)], check=True)
    preview(PREVIEW)


if __name__ == "__main__":
    main()
