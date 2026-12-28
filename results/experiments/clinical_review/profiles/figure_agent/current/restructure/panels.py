"""Panels d and e of the England figure at 81 mm, because panel f (forecast error) left the figure."""

import sys
from pathlib import Path

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "geography"))
import fig_places as P  # noqa: E402

P.N.OUT = HERE / "out"
P.SMALL = (81.0, 48.0)
P.temperature()
P.power()
