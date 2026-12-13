"""Reproduce temporal donor steering, matched local students and the illustrated report.

Run with the project interpreter from the repository root. CUDA and the three pinned
checkpoints are required. Setting CUDA_VISIBLE_DEVICES selects the experiment GPU.
"""

import subprocess
import sys
from pathlib import Path

from attention_cases import run as cases
from attention_report import run as report

HERE = Path(__file__).resolve().parent


def run():
    cases()
    for family in ("chronos2", "t0gamma", "timestral"):
        for script in (
            "attention_forecast",
            "attention_external",
            "attention_placebo",
            "attention_student",
            "attention_controls",
        ):
            command = (
                [sys.executable, str(HERE / f"{script}.py"), family]
                if family == "chronos2"
                else [sys.executable, str(HERE / "foundation_runtime.py"), script, family]
            )
            subprocess.run(command, check=True)
    report()


if __name__ == "__main__":
    run()
