"""Shared inputs and layout of Figure 5 (first proof): variation in forecast errors across sites and days.

Brief: ``../forecasting.md`` section 2 (21 December 2026); shared rules in ``../README.md``.

    a  site CRPS against gross internal area, CHP state   b  site CRPS against earlier interval width
    c  site-mean CRPS by day of the week, bank holidays apart, one facet per service class

Response everywhere: day-ahead Chronos-3 Large with up to 32,768 half-hours of meter history, the
bank-holiday flag and the issued temperature forecast, all 103 native quantile levels
(``large_c32768_temp_103`` in ``code/scripts/hospital_profiles/site_analysis.py``), test period
1 June 2025-8 May 2026. CRPS is the percentage of each site's mean half-hour grid demand over
1 June 2023-30 March 2025; sites are weighted equally.

Inputs are the existing site summaries in ``profiles/sites`` (no new scoring): the unlabelled
``internal_points.csv`` (77 rows, local only) and ``weekday.csv``. Style is the draft's
``_nature``/``_framework`` (results/papers/clinical_forecasting/focused/figure_code), imported
read-only; ``N.OUT`` points at ``./out``.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[5]
STYLE = ROOT / "results/papers/clinical_forecasting/focused/figure_code"
if str(STYLE) not in sys.path:
    sys.path.insert(0, str(STYLE))

import _framework as F  # noqa: E402
import _nature as N  # noqa: E402

N.OUT = HERE / "out"

PROFILES = ROOT / "results/experiments/clinical_review/profiles"
SITES = PROFILES / "sites"
MODEL = "large_c32768_temp_103"

HALF, FULL = N.WIDTHS["half"], N.WIDTHS["full"]
TEXT, LABEL, INK = F.TEXT, F.LABEL, F.INK

# Axis wording (the shared brief: "grid demand" on axes; the denominator is explained in the caption).
CRPS_LABEL = "CRPS (% of mean grid demand)"
WIDTH_LABEL = "Earlier 80% interval width (% of mean grid demand)"
AREA_LABEL = N.LABELS["floor_area"]

# Row 1 (a and b): shared vertical scale and geometry (mm).
ROW1_H = 56.0
AX_Y, AX_H = 10.0, 39.5
KEY_Y = ROW1_H - 3.0  # centre line of the key row above the axes
CRPS_LIM = (0.9, 40.0)
CRPS_TICKS = [1, 2, 5, 10, 20]

# CHP states (brief: monochrome, separate from the service colours).
CHP = {  # state in internal_points -> (key text, marker kwargs)
    "Reported zero": ("zero CHP units", dict(marker="o", mfc=INK, mec=INK, mew=0.0)),
    "Reported units": ("CHP units", dict(marker="o", mfc=N.OPEN_FACE, mec=INK, mew=N.OPEN_EDGE)),
    "Unknown": ("CHP unknown", dict(marker="x", mfc="none", mec=N.SECONDARY, mew=0.8)),
}
SERVICE = {
    "Acute": "acute",
    "Other inpatient": "other inpatient",
    "Other clinical": "other clinical",
}


def figure(width: float, height: float):
    import matplotlib.pyplot as plt

    fig = plt.figure(figsize=(width * N.MM, height * N.MM))
    fig._nature_size = (width, height)
    fig._nature_margins = dict(N.MARGIN)
    return fig


def axes_mm(fig, x, y, w, h):
    return F.axes_mm(fig, x, y, w, h)


def sig3(x: pd.Series) -> pd.Series:
    """Round to three significant figures (floor area is a quasi-identifier)."""
    out = x.astype(float).copy()
    ok = out.notna() & (out > 0)
    mag = np.floor(np.log10(out[ok]))
    out[ok] = np.round(out[ok] / 10**mag, 2) * 10**mag
    return out


def points() -> pd.DataFrame:
    """The 77 unlabelled site rows, with the checks of the brief."""
    d = pd.read_csv(SITES / "internal_points.csv")
    assert len(d) == 77 and d.crps.notna().all() and d.earlier_width.notna().all()
    assert d.service.value_counts().to_dict() == {
        "Other clinical": 40,
        "Other inpatient": 26,
        "Acute": 11,
    }
    # The site table carries the 103-level temperature model (README section 1).
    means = d.groupby("service").crps.mean().round(2).to_dict()
    assert means == {"Acute": 10.18, "Other clinical": 7.5, "Other inpatient": 7.63}, means
    assert round(d.crps.mean(), 2) == 7.93
    known = d[d.floor_m2.notna()]
    assert len(known) == 62 and known.chp.value_counts().to_dict() == {
        "Reported zero": 46,
        "Reported units": 11,
        "Unknown": 5,
    }
    missing = d[d.floor_m2.isna()]
    assert (
        len(missing) == 15
        and missing.chp.eq("Unknown").all()
        and missing.service.eq("Other clinical").all()
    )
    d["floor_m2_3sf"] = sig3(d.floor_m2)
    return d


def log_axis(ax, axis: str, lim, ticks, fmt="{:g}"):
    from matplotlib.ticker import FixedFormatter, FixedLocator, LogLocator, NullFormatter

    getattr(ax, f"set_{axis}scale")("log")
    getattr(ax, f"set_{axis}lim")(*lim)
    a = getattr(ax, f"{axis}axis")
    a.set_major_locator(FixedLocator(ticks))
    a.set_major_formatter(FixedFormatter([fmt.format(t) for t in ticks]))
    a.set_minor_locator(LogLocator(base=10, subs=np.arange(2, 10), numticks=20))
    a.set_minor_formatter(NullFormatter())


def key(fig, x0_mm: float, y_mm: float, entries, **kw):
    """One borderless key row; ``entries`` = [(handle kwargs, text)]."""
    from matplotlib.lines import Line2D

    w, h = fig._nature_size
    handles = [Line2D([], [], ls=e.pop("ls", "none"), **e) for e, _ in entries]
    labels = [t for _, t in entries]
    return fig.legend(
        handles,
        labels,
        loc="center left",
        bbox_to_anchor=(x0_mm / w, y_mm / h),
        bbox_transform=fig.transFigure,
        ncol=len(labels),
        frameon=False,
        handlelength=kw.pop("handlelength", 0.9),
        handletextpad=0.35,
        columnspacing=1.1,
        fontsize=TEXT,
        **kw,
    )
