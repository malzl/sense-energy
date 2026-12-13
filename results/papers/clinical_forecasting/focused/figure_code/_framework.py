"""Shared layout of the study-design figure (float ``fig_framework``, Fig. 1 of the draft): an
explainer drawn in millimetres at print size, one script per panel (``meta_framework_a`` to ``_e``).

Panels: a sites and linked sources (half), b calendar of the record, periods, bank holidays and
history lengths (half), c one forecast issue on real data with the quantile levels and the leads
(full), d forecasts compared and the information each receives (half), e evaluation (half).

Every fact comes from the draft's Methods and Results (see the panel scripts); the only data are
frozen, anonymous CSVs of the draft (the example week of Fig. 3a) and the project's bank-holiday
calendar (read only). Text in the artwork: 6.5 pt (7 pt for axis labels), never bold, sentence
case. Flat shapes, outlines 0.6 pt or none, light tints of the role and group colours of
``_nature``. Graphics in a, b and c start at the same distance from the panel's left edge
(``GRID_X``), so they line up down the left column.
"""

from __future__ import annotations

import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import _nature as N  # noqa: E402
import matplotlib.colors as mcolors  # noqa: E402
import numpy as np  # noqa: E402

FROZEN = N.DRAFT / "figures"
ROW = {"top": 36.0, "task": 40.0, "bottom": 60.0}  # panel heights (mm) by row
GRID_X = 22.0  # left edge of the graphics in a, b and c (mm); labels sit to its left
TEXT = N.FONT["tick"]  # annotation text (6.5 pt)
LABEL = N.FONT["label"]  # axis labels and the few headings (7 pt)
INK = "#000000"
OUTLINE = dict(lw=N.LW["reference"], ec=N.SECONDARY)  # 0.6 pt outlines
LIGHT_RULE = "#D0D0D0"  # hairline separators and empty cells
# Quantile levels of every forecast (Methods, "Assessment of forecast accuracy").
LEVELS = (0.05, 0.10, 0.20, 0.25, 0.30, 0.40, 0.50, 0.60, 0.70, 0.75, 0.80, 0.90, 0.95)
ISSUE_HOUR = 16.5  # forecasts issued at 16:30 local time


def canvas(width, height: float):
    """Figure of exact size whose single axes covers it in millimetre data units (axis off)."""
    fig, ax = N.panel(width, height, left=0.0, right=0.0, top=0.0, bottom=0.0)
    w, h = fig._nature_size
    ax.set_xlim(0, w)
    ax.set_ylim(0, h)
    ax.axis("off")
    return fig, ax


def axes_mm(fig, x: float, y: float, w: float, h: float):
    """Data axes placed at (x, y) with size (w, h), all in millimetres from the bottom left."""
    W, H = fig._nature_size
    return fig.add_axes([x / W, y / H, w / W, h / H])


def tint(colour: str, share: float = 0.15) -> tuple:
    """Light tint of a colour: ``share`` of the colour on white (flat, no transparency)."""
    rgb = np.array(mcolors.to_rgb(colour))
    return tuple(share * rgb + (1 - share) * np.ones(3))


def text(ax, x: float, y: float, s: str, size: float = TEXT, **kw):
    kw.setdefault("color", INK)
    return ax.text(x, y, s, fontsize=size, **kw)


def marker_size(marker: str) -> float:
    """Equal-area marker size (points) on the shared line-marker scale."""
    return N.LINE_MARKER * N.MARKER_SCALE[marker]
