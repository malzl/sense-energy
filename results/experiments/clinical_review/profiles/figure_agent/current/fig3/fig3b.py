"""Fig. 3b with blue ensemble bands (rule of 22 December 2026: quantiles are always blue unless
colour shows the site type). Data, checks and drawing are those of ``../../figure3/fig3b_traces.py``
(kept unchanged); only the two band tones differ, set to the tones of Figs. 1c and 1d on white.
"""

import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.dont_write_bytecode = True
sys.path[:0] = [str(HERE.parent / "fig1"), str(HERE.parents[1] / "figure3")]

import fig3b_traces as old  # noqa: E402
from _layout import QUANTILES, N  # noqa: E402
from matplotlib.colors import to_hex, to_rgb  # noqa: E402

N.OUT = HERE / "out"


def on_white(layers):
    """Opaque tone of ``layers`` stacked bands at the common band opacity."""
    keep = (1 - N.BAND_ALPHA) ** layers
    return to_hex([1 - (1 - c) * (1 - keep) for c in to_rgb(QUANTILES)])


if __name__ == "__main__":
    old.BAND_OUTER, old.BAND_INNER = on_white(1), on_white(2)
    old.main()
