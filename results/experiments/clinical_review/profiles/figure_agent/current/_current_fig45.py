"""Shared helper of the Figure 4 and 5 panels (brief ``README.md`` of 22 December 2026).

Every panel script takes ``--cadence`` (``24h`` now; ``12h`` and ``6h`` when the six-hourly
tables arrive) and reads only ``data/<cadence>/`` here and
``profiles/rolling/private/figure_brief/<cadence>/``. ``read`` checks the test definition on every
row of every file (period, test start and end, refresh interval), so a table from another split
or cadence stops the build. Check numbers quoted in the brief are asserted for ``24h`` only.

Style: the draft's ``_nature``, ``_descriptive`` and ``_framework``
(``results/papers/clinical_forecasting/focused/figure_code``), imported read-only. ``use_out``
points ``N.OUT`` at the panel folder. Methods share one colour, line style and marker throughout
Figure 4 (``METHODS``, brief order); site-group colours and shapes stay with the sites (Fig. 5).
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent  # .../figure_agent/current
ROOT = HERE.parents[5]  # repository root
STYLE = ROOT / "results/papers/clinical_forecasting/focused/figure_code"
PROFILES = HERE.parents[1]
for _p in (STYLE, ROOT / "code/src"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import _descriptive as D  # noqa: E402
import _framework as F  # noqa: E402
import _nature as N  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

TEST = {"period": "test", "test_start": "2025-04-01", "test_end": "2026-05-08"}
REFRESH = {"24h": 24, "12h": 12, "6h": 6}
# The three refresh schedules share issues: every cadence starts with the 16:30 issue of 31 March
# 2025. Issues and errors per method (brief); never add sample sizes across schedules.
FIRST_ISSUE = "2025-03-31T16:30:00"
LAST_ISSUE = {"24h": "2026-05-07T16:30:00"}
ISSUES = {"24h": 399, "6h": 1_596}  # not carried by the tables; recorded for the notes
ERRORS = {"24h": 9_584_082, "6h": 38_237_341}  # eligible forecast errors per method, all 336 leads
FULL, HALF, THIRD = N.WIDTHS["full"], N.WIDTHS["half"], N.WIDTHS["third"]
TEXT, LABEL = N.FONT["tick"], N.FONT["label"]

# Figure 4: (key, direct label, colour, line style, marker, filled). Brief order. The two weekly
# references are greys of different depth with dotted and dash-dot strokes; pentagons mark the
# references, diamonds the learned forecasts; open versus filled separates each pair in greyscale.
# Circles, squares and triangles stay with the site groups (Figs 2 and 5).
METHODS = [
    ("cpu_lastweek", "Previous week", "#8A8A8A", (0, (1.0, 1.2)), "p", False),
    ("cpu_ewma", "Eight-week weighted mean", "#3A3A3A", (0, (4.0, 1.4, 1.0, 1.4)), "p", True),
    ("cpu_uni", "LightGBM", N.ROLE["trained"], (0, (3.2, 1.6)), "D", False),
    ("large", "Chronos-3 Large", N.ROLE["foundation"], "-", "D", True),
]
MEAN_DEMAND = "% of mean demand"
METHOD_MARKER_SCALE = {"p": 1.05, "D": N.MARKER_SCALE["D"]}
DAYS = [f"day_{k}" for k in range(1, 8)]

# Names of all ten meter-only methods (Fig. 5d and checks).
METHOD_NAMES = {
    "cpu_latest": "Latest reading",
    "cpu_climatology": "Climatology",
    "cpu_lastweek": "Previous week",
    "cpu_ewma": "Eight-week weighted mean",
    "cpu_sarima": "Seasonal autoregression",
    "cpu_kde": "Kernel density",
    "cpu_uni": "LightGBM",
    "c2": "Chronos-2",
    "base": "Chronos-3 Base",
    "large": "Chronos-3 Large",
}


def cadence() -> str:
    p = argparse.ArgumentParser()
    p.add_argument("--cadence", default="24h", choices=sorted(REFRESH))
    return p.parse_args().cadence


def data_dir(cad: str) -> Path:
    return HERE / "data" / cad


def private_dir(cad: str) -> Path:
    return PROFILES / "rolling/private/figure_brief" / cad


def read(path: Path, cad: str) -> pd.DataFrame:
    """Read a table and check the test definition and cadence on every row."""
    d = pd.read_csv(path)
    for col, value in TEST.items():
        assert d[col].astype(str).eq(value).all(), (path.name, col)
    assert d.refresh_hours.eq(REFRESH[cad]).all(), (path.name, "refresh_hours")
    assert d.first_issue.astype(str).eq(FIRST_ISSUE).all(), (path.name, "first_issue")
    if cad in LAST_ISSUE:
        assert d.last_issue.astype(str).eq(LAST_ISSUE[cad]).all(), (path.name, "last_issue")
    return d


def use_out(folder: Path) -> None:
    N.OUT = folder / "out"


def figure(width: float, height: float):
    import matplotlib.pyplot as plt

    fig = plt.figure(figsize=(width * N.MM, height * N.MM))
    fig._nature_size = (width, height)
    fig._nature_margins = dict(N.MARGIN)
    return fig


def axes_mm(fig, x, y, w, h):
    return F.axes_mm(fig, x, y, w, h)


def method_line(ax, x, y, key, *, lw=None, markers=True, **kw):
    """One method in its colour, stroke and marker (white face when open)."""
    _, _, colour, ls, marker, filled = next(m for m in METHODS if m[0] == key)
    ax.plot(x, y, color=colour, ls=ls, lw=lw or N.LW["reference"], solid_capstyle="butt", **kw)
    if markers:
        method_marker(ax, x, y, key, **kw)


def method_marker(ax, x, y, key, scale=1.0, **kw):
    _, _, colour, _, marker, filled = next(m for m in METHODS if m[0] == key)
    ms = N.MARKER * METHOD_MARKER_SCALE[marker] * scale
    ax.plot(
        x,
        y,
        ls="none",
        marker=marker,
        ms=ms,
        mfc=colour if filled else N.OPEN_FACE,
        mec=colour,
        mew=0.0 if filled else N.OPEN_EDGE * 0.85,
        **kw,
    )


def close(value: float, target: float, places: int = 2) -> bool:
    return round(float(value), places) == round(target, places)


__all__ = ["D", "F", "N", "np", "pd"]
