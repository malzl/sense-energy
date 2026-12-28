"""Shared layout of the first proof of Figure 1 (page 3, ``fig:framework``).

Brief: ``../README.md``. Five panels, each one PDF drawn at its print size and included at natural
size by the article's ``\\panel`` macro (letters are set by LaTeX):

    a cohort (81 mm)          b dates of each source (81 mm)
    c linked fortnight around the spring bank holiday 2024 (168 mm)
    d one day-ahead forecast issued 16:30 on Wednesday 8 October 2025 (168 mm)
    e comparison key (left) and CRPS per half-hour under Thursday in d (168 mm)

Style: the draft's ``_nature`` (type 7/6.5 pt, line weights, colour vocabulary) and ``_framework``
(millimetre canvas, tints) from ``results/papers/clinical_forecasting/focused/figure_code``, imported
read-only. Their ``save`` writes into ``N.OUT``; this module points ``N.OUT`` at ``./out`` so
nothing is written next to the original panels.

House rules (user, 2026-12-15): the artwork holds data, axes with units, plain legends, facet names
and panel letters. No notes, arrows, call-outs, value labels or coloured text; explanations go in
the caption. Every colour has a second cue (line style, position or tone).

Panels c, d and e share the full-width axes frame ``LEFT``/``AXIS_W`` so that their left edges and
the time axes of d and e line up exactly.
"""

from __future__ import annotations

import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[6]  # repository root
STYLE = ROOT / "results/papers/clinical_forecasting/focused/figure_code"
for _p in (STYLE, ROOT / "code/src"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import _framework as F  # noqa: E402
import _nature as N  # noqa: E402

N.OUT = HERE / "out"  # keep the original panels untouched

PROFILES = ROOT / "results/experiments/clinical_review/profiles"
FRAMEWORK = PROFILES / "figure_agent/framework"

# Geometry (mm).
FULL = N.WIDTHS["full"]  # 168
HALF = N.WIDTHS["half"]  # 81
LEFT = N.MARGIN["left"]  # 13: left edge of the axes in c, d and e
RIGHT = 4.0  # room for the last time label ("24:00")
AXIS_W = FULL - LEFT - RIGHT  # 151
TOP_ROW = 28.0  # height of a and b

TEXT = F.TEXT  # 6.5 pt
LABEL = F.LABEL  # 7 pt
INK = F.INK
CREDIT = (
    "This product contains data provided by The Oxford Partnership. Other than providing certain "
    "data sets, The Oxford Partnership has not been involved in the development of this product "
    "and accepts no responsibility whatsoever for the accuracy, completeness or reliability of "
    "this product, nor for the use or reliance any reader may give to it."
)

# Shading of the calendar in c (two tones, so they also differ in greyscale).
WEEKEND = "#ECECEC"
HOLIDAY = "#D2D2D2"
# Observations made after the forecast issue in d.
AFTER_ISSUE = "#F1F1F1"


def axes_mm(fig, x, y, w, h):
    return F.axes_mm(fig, x, y, w, h)


def figure(width, height):
    """Empty figure of exact size (mm) with the bookkeeping that ``N.save`` expects."""
    import matplotlib.pyplot as plt

    fig = plt.figure(figsize=(width * N.MM, height * N.MM))
    fig._nature_size = (width, height)
    fig._nature_margins = dict(N.MARGIN)
    return fig


def bank_holidays():
    """Weekday bank holidays of England and Wales (project calendar, read only)."""
    import pandas as pd

    from sense_energy.experiments.features import _holiday_set

    days = pd.DatetimeIndex(sorted(pd.to_datetime(list(_holiday_set(range(2022, 2027))))))
    return days[days.dayofweek < 5]
