"""Launch a research script with the isolated model interpreter and project dependencies.

Usage from the repository root: .venv/bin/python code/scripts/research_scope/foundation_runtime.py foundation_record timestral ifs
"""

import os
import sys
import sysconfig
from pathlib import Path

from sense_energy.config import load_config
from sense_energy.experiments.external import interpreter

if __name__ == "__main__":
    scripts = Path(__file__).resolve().parent
    script = scripts / (sys.argv[1] + ".py")
    model = sys.argv[2]
    cfg = load_config("code/configs/experiments/poc.yaml")
    python = interpreter(cfg["external_models"][model])
    # Append project-only dependencies after the isolated runtime's own torch and model packages.
    bootstrap = "import runpy,sys; sys.path.extend(sys.argv[1:5]); sys.argv=sys.argv[5:]; runpy.run_path(sys.argv[0],run_name='__main__')"
    os.execv(
        python,
        [
            python,
            "-c",
            bootstrap,
            sysconfig.get_path("purelib"),
            str(scripts.parent.parent / "src"),
            str(scripts.parent / "external"),
            str(scripts),
            str(script),
            *sys.argv[2:],
        ],
    )
