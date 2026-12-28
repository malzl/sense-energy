"""Shared layout of Figure 1, second proof (brief ``../README.md`` of 21 December 2026).

    a data (81 mm)                      b dates of each source (81 mm), rows aligned with a
    c one seven-day forecast issued 16:30 on Monday 6 October 2025 (168 mm)
    d models | information compared | verification (168 mm)
    e reserved in the working proof only (weather scenarios), plus a clean a-d option

Style is the draft's ``_nature`` and ``_framework`` (results/papers/clinical_forecasting/focused/
figure_code), imported read-only; ``N.OUT`` points at ``./out``. House rules: data, axes with units,
plain keys, row and facet names, panel letters set by LaTeX; no notes, arrows, call-outs or value
labels; text in ink in two sizes; every colour has a second cue.

The inventory rows of a and the coverage rows of b share ``ROW_Y`` so they read across the gutter.
"""

from __future__ import annotations

import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[6]
STYLE = ROOT / "results/papers/clinical_forecasting/focused/figure_code"
for _p in (STYLE, ROOT / "code/src"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import _framework as F  # noqa: E402
import _nature as N  # noqa: E402

N.OUT = HERE / "out"

PROFILES = ROOT / "results/experiments/clinical_review/profiles"
FRAMEWORK = PROFILES / "figure_agent/framework"
DATA = HERE / "data"

FULL, HALF = N.WIDTHS["full"], N.WIDTHS["half"]
TEXT, LABEL, INK = F.TEXT, F.LABEL, F.INK

# Top row (a and b).
TOP_H = 52.0
ROW_PITCH = 5.6  # inventory rows (mm)
ROW_Y = [TOP_H - 25.5 - i * ROW_PITCH for i in range(5)]  # centres, top to bottom
SOURCES = [  # (label, detail) proposed artwork copy of the brief
    ("Electricity demand from the grid", "Half-hourly meter readings, 84 meters"),
    (
        "Buildings and energy systems",
        "Floor area, heating, on-site generation and connection capacity",
    ),
    ("Calendar variables", "Time of day, weekday and bank holidays"),
    (
        "Weather forecasts",
        "Air temperature at 2 m, solar irradiance, precipitation, wind and humidity",
    ),
    ("Visitation data", "Daily footfall estimates from mobile phones, 23 sites in 2024"),
]

AFTER_ISSUE = "#F1F1F1"  # background of readings revealed after the issue
SOURCE_BAR = "#595959"  # coverage bars of sources without a colour of their own
CREDIT = (
    "This product contains data provided by The Oxford Partnership. Other than providing certain "
    "data sets, The Oxford Partnership has not been involved in the development of this product "
    "and accepts no responsibility whatsoever for the accuracy, completeness or reliability of "
    "this product, nor for the use or reliance any reader may give to it."
)


def figure(width, height):
    import matplotlib.pyplot as plt

    fig = plt.figure(figsize=(width * N.MM, height * N.MM))
    fig._nature_size = (width, height)
    fig._nature_margins = dict(N.MARGIN)
    return fig


def canvas(fig):
    """Axes covering the whole figure in millimetres, axis off."""
    w, h = fig._nature_size
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, w)
    ax.set_ylim(0, h)
    ax.axis("off")
    return ax


def axes_mm(fig, x, y, w, h):
    return F.axes_mm(fig, x, y, w, h)


def bank_holidays():
    import pandas as pd

    from sense_energy.experiments.features import _holiday_set

    days = pd.DatetimeIndex(sorted(pd.to_datetime(list(_holiday_set(range(2022, 2027))))))
    days = days[days.dayofweek < 5]
    early = days[(days >= "2023-01-02") & (days <= "2025-05-26")]
    test = days[(days >= "2025-06-01") & (days <= "2026-05-08")]
    assert len(early) == 22 and len(test) == 7, (len(early), len(test))
    return early, test
