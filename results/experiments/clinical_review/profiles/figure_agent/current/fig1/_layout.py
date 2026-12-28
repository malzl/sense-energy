"""Shared layout of Figure 1 for the brief of 22 December 2026 (``../README.md``).

    a map and site counts (81 mm)       b dates of each source and the inputs (81 mm)
    c one forecast issued 16:30 on Thursday 30 April 2026, the next 336 half-hours (168 mm)
    d the inputs at that issue, one time axis (168 mm)
    e the four kinds of model on one real week at the same site (168 mm)

Updated from the second framework proof (``../../framework/figure1_v2``, kept unchanged): revised
split (test from 1 April 2025), 31 weekday bank holidays, the rolling example trace, the two actual
temperature inputs; d and e redrawn at Nicolas's request of 22 December. Style is the draft's ``_nature`` and
``_framework`` (imported read-only); ``N.OUT`` points at ``./out``. Values of the anonymous example
site are written only to ``./private`` (local, never shared).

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
DATA = HERE.parent / "data"  # brief tables (aggregate)
PRIVATE_IN = PROFILES / "rolling/private/figure_brief"  # anonymous example, local only
PRIVATE = HERE / "private"  # plotted values of the example, local only

FULL, HALF = N.WIDTHS["full"], N.WIDTHS["half"]
TEXT, LABEL, INK = F.TEXT, F.LABEL, F.INK

# Top row (a and b).
TOP_H = 56.0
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
        "Air temperature at 2 m, precipitation, wind, humidity and solar irradiance",
    ),
    ("Visitation data", "Daily footfall estimates from mobile phones, 23 sites in 2024"),
]

AFTER_ISSUE = "#F1F1F1"  # background of readings revealed after the issue
WEEKEND, HOLIDAY = "#ECECEC", "#D2D2D2"  # day shading, as in Fig. 3c
QUANTILES = N.ROLE["foundation"]  # quantiles are always blue unless colour shows the site type
SOURCE_BAR = "#595959"  # coverage bars of sources without a colour of their own
CREDIT = (
    "This product contains data provided by The Oxford Partnership. Other than providing certain "
    "data sets, The Oxford Partnership has not been involved in the development of this product "
    "and accepts no responsibility whatsoever for the accuracy, completeness or reliability of "
    "this product, nor for any advice contained within it or for the use or reliance any reader "
    "may give to it."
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
    """Weekday bank holidays in the meter record (``fig1_holidays.csv``): 20 before and 11 in the test."""
    import pandas as pd

    h = pd.read_csv(DATA / "fig1_holidays.csv", parse_dates=["date"])
    assert len(h) == 31 and h.date.dt.dayofweek.lt(5).all()
    assert h.in_test.sum() == 11 and h.loc[h.in_test, "period"].eq("test").all()
    early, test = pd.DatetimeIndex(h.date[~h.in_test]), pd.DatetimeIndex(h.date[h.in_test])
    assert test.min() == pd.Timestamp("2025-04-18") and test.max() == pd.Timestamp("2026-05-04")
    return early, test


def swatch(cv, x, y, colour, text, w=3.4, layers=1, alpha=None):
    """Key entry: a filled swatch centred at height y (mm) with its label to the right."""
    from matplotlib.patches import Rectangle

    for _ in range(layers):
        cv.add_patch(Rectangle((x, y - 1.0), w, 2.0, fc=colour, alpha=alpha, ec="none"))
    F.text(cv, x + w + 1.0, y, text, va="center")


def private_csv(frame, name):
    """Write plotted values of the anonymous example to ./private (kept on this machine)."""
    PRIVATE.mkdir(exist_ok=True)
    frame.to_csv(PRIVATE / f"{name}_data.csv", index=False)
