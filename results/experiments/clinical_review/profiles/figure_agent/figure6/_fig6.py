"""Shared style of Figure 6, first proof (brief ``../forecasting.md``, section 3).

    a  bank holidays: Chronos-3 Large with meter history only and with the holiday calendar on
       each of the 29 weekday bank holidays (22 earlier, 7 test), and the mean gain   (full width)
    b  weekend reduction in daytime demand against the holiday gain, 29 and 7 holidays (half)
    c  gain from issued over typical temperature, Chronos-3 Large and LightGBM, day 1  (half)
    d  earlier visits: not drawn (only the aggregate is verified; see NOTES.md)

Style is the draft's ``_nature`` and ``_framework`` (results/papers/clinical_forecasting/focused/
figure_code), imported read-only; ``N.OUT`` points at ``./out``. House rules: data, axes with
units, plain keys, row and facet names, panel letters set by LaTeX; no titles, notes, arrows,
call-outs or value labels; text in ink in two sizes; every colour has a second cue.
"""

from __future__ import annotations

import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[5]
STYLE = ROOT / "results/papers/clinical_forecasting/focused/figure_code"
if str(STYLE) not in sys.path:
    sys.path.insert(0, str(STYLE))

import _framework as F  # noqa: E402
import _nature as N  # noqa: E402

N.OUT = HERE / "out"
DATA = HERE / "data"

FULL, HALF = N.WIDTHS["full"], N.WIDTHS["half"]
TEXT, LABEL, INK = F.TEXT, F.LABEL, F.INK

# Axis wording. The brief names the measured quantity "grid demand"; the draft's LABELS say
# "import", so the three strings are kept here rather than in the read-only style module.
CRPS = "CRPS (% of mean grid demand)"
GAIN = "Gain in CRPS (percentage points)"
WEEKEND = "Weekend reduction in daytime grid demand (%)"

CHRONOS = N.ROLE["foundation"]
LIGHTGBM = N.ROLE["trained"]
CONNECTOR = N.NEUTRAL
FIT_LINE = "#3A3A3A"
CREDIT = None  # no visit data are drawn in this figure


def figure(width, height):
    import matplotlib.pyplot as plt

    fig = plt.figure(figsize=(width * N.MM, height * N.MM))
    fig._nature_size = (width, height)
    fig._nature_margins = dict(N.MARGIN)
    return fig


def canvas(fig):
    w, h = fig._nature_size
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, w)
    ax.set_ylim(0, h)
    ax.axis("off")
    return ax


def axes_mm(fig, x, y, w, h):
    ax = F.axes_mm(fig, x, y, w, h)
    N.style_axis(ax)
    return ax


def zero(ax, axis="x"):
    N.reference(ax, **{axis: 0.0})
