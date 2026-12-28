"""Weekly post hoc probes use 1/12 of the horizon, hence 14 hours."""

from pathlib import Path
import re

root = Path(__file__).parent.resolve()
for folder in (root, root.parent / "projection", root.parent / "multiscale"):
    for path in folder.glob("*.csv"):
        if not path.name.startswith(("proenfo_", "entsoe_1H", "ercot_1H")):
            continue
        txt = path.read_text()
        out = re.sub(r",(ramp|peak)_2h,", r",\1_14h,", txt)
        if txt != out:
            path.write_text(out)
