"""Refresh the live replication inventory and both PDFs as complete tables arrive."""

import json
import subprocess
import sys
import time
from pathlib import Path

from foundation_status import status

from sense_energy.config import REPORTS_DIR


def run():
    out = REPORTS_DIR / "foundation_comparison"
    scripts = Path(__file__).parent
    previous = None
    while True:
        st = status()
        path = out / "run_status.json"
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps(st, indent=2) + "\n")
        tmp.replace(path)
        checks = []
        for m, info in st["models"].items():
            checks.extend((m, k, v) for k, v in info["completed"].items())
            for w, record in info["record"].items():
                checks.extend((m, w + " " + k, v) for k, v in record.items() if isinstance(v, bool))
        done = all(v for _, _, v in checks)
        if checks != previous:
            for script in ("foundation_report", "foundation_atlas"):
                subprocess.run([sys.executable, str(scripts / f"{script}.py")], check=True)
            print(f"{sum(v for _, _, v in checks)}/{len(checks)} scored checks", flush=True)
            previous = checks
        if done:
            break
        time.sleep(45)


if __name__ == "__main__":
    run()
