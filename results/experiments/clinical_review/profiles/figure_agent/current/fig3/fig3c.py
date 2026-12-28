"""Fig. 3c with a legend for the weekend and bank-holiday shading (rule of 22 December 2026).

Data, checks and drawing are those of ``../../figure3/fig3c_visits.py`` (kept unchanged). The panel
is 4 mm taller; the two swatches of Fig. 1 sit in one row under the date label.
"""

import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.dont_write_bytecode = True
sys.path[:0] = [str(HERE.parent / "fig1"), str(HERE.parents[1] / "figure3")]

import fig3c_visits as old  # noqa: E402
from _layout import FULL, HOLIDAY, WEEKEND, N, canvas, swatch  # noqa: E402

N.OUT = HERE / "out"
EXTRA = 4.0  # mm
SAVE = N.save


def save(fig, name, **kw):
    cv = canvas(fig)
    centre = (old.LEFT + FULL - old.RIGHT) / 2
    swatch(cv, centre - 18.0, 1.4, WEEKEND, "weekend")
    swatch(cv, centre - 0.5, 1.4, HOLIDAY, "bank holiday")
    SAVE(fig, name, **kw)


if __name__ == "__main__":
    assert (old.WEEKEND, old.HOLIDAY) == (WEEKEND, HOLIDAY)
    old.HEIGHT += EXTRA
    old.TRACKS = {k: (bottom + EXTRA, h) for k, (bottom, h) in old.TRACKS.items()}
    N.save = save
    old.main()
