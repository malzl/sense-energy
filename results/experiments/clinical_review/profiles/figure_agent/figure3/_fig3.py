"""Shared layout of the Figure 3 proof (weather forecasts and visitation).

Brief: ``../README.md`` (sections "Figure 3" and "Shared delivery and credits").

    a regional map: ensemble median 2 m air temperature, 12:00 UTC 1 July 2025 (TIGGE)   b four local traces (IFS open data)
    c 20 May to 2 June 2024: daily visits above half-hourly grid demand (15 sites)

Each panel is one PDF at print size, included at natural size by the article's ``\\panel`` macro
(LaTeX sets the letters). Style from the draft's ``_nature`` and ``_weather`` in
``results/papers/clinical_forecasting/focused/figure_code`` (imported read-only; ``N.OUT`` points
at ``./out`` so the original panels are never overwritten).

House rules: data, axes with units, one plain key, facet names and panel letters only. No notes,
arrows, call-outs, leader lines or value labels; text in ink; colour always with a second cue.

Privacy: site codes, trust names and coordinates are used in memory only. Exports hold
aggregates across members or sites, the 48 masked map positions already published in Fig. 2, and
no grid-point coordinates.
"""

from __future__ import annotations

import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[5]  # repository root
STYLE = ROOT / "results/papers/clinical_forecasting/focused/figure_code"
for _p in (STYLE, ROOT / "code/src", ROOT / "code/scripts/hospital_forecast_v2"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import _nature as N  # noqa: E402

N.OUT = HERE / "out"

PROFILES = ROOT / "results/experiments/clinical_review/profiles"
WEATHER = ROOT / "code/data/external/weather"
IFS_RUN = WEATHER / "ifs_ens/sites/20250630T00z.parquet"
ISSUE = "2025-06-30"  # 00 UTC run
MAP_STEP = 36  # h: 12:00 UTC on 1 July 2025
WINDOW = (0, 48)  # h shown in b (the whole local extract; the brief allows it for context)

FULL = N.WIDTHS["full"]
TEXT = N.FONT["tick"]
LABEL = N.FONT["label"]
INK = "#000000"
# Ensemble shading in b (one key for all four traces): two neutral tones and a black median.
BAND_OUTER = "#D9D9D9"  # 10th-90th percentiles
BAND_INNER = "#A8A8A8"  # 25th-75th percentiles
MEDIAN = "#000000"
# Calendar shading in c (as in the first proof of Fig. 1c).
WEEKEND = "#ECECEC"
HOLIDAY = "#D2D2D2"
CREDIT_VISITS = (
    "This product contains data provided by The Oxford Partnership. Other than providing certain "
    "data sets, The Oxford Partnership has not been involved in the development of this product "
    "and accepts no responsibility whatsoever for the accuracy, completeness or reliability of "
    "this product, nor for any advice contained within it or for the use or reliance any reader "
    "may give to it."
)
CREDIT_WEATHER = (
    "Map: ECMWF ensemble forecasts from the TIGGE archive; Natural Earth boundaries. "
    "Local traces: Contains ECMWF open data (IFS ensemble, CC BY 4.0)."
)


def figure(width: float, height: float):
    import matplotlib.pyplot as plt

    fig = plt.figure(figsize=(width * N.MM, height * N.MM))
    fig._nature_size = (width, height)
    fig._nature_margins = dict(N.MARGIN)
    return fig


def axes_mm(fig, x, y, w, h):
    W, H = fig._nature_size
    return fig.add_axes([x / W, y / H, w / W, h / H])


def study_point():
    """Codes of the study sites at the 0.25-degree grid point serving the most of them.

    Rule of the brief: nearest 0.25-degree point from the private site coordinates (as the
    extraction in ``sense_energy.data.ifs_ens`` does on the 0p25 grid), restricted to the 77
    study sites; the point with most sites. Returns (codes, n_trusts, n_points, lat, lon); the
    coordinates stay in memory (used only to place the broad locator).
    """
    import numpy as np
    import pandas as pd
    from common import load_panel

    _, roster = load_panel()
    geo = pd.read_parquet(ROOT / "code/data/geo/sites_geo.parquet")
    r = roster.merge(geo[["site_code", "latitude", "longitude"]], left_on="site", right_on="site_code")
    assert len(r) == 77 and r.latitude.notna().all()
    r["glat"] = np.round(r.latitude * 4) / 4
    r["glon"] = np.round(r.longitude * 4) / 4
    g = r.groupby(["glat", "glon"]).agg(n=("site", "size"), trusts=("trust", "nunique"))
    (lat, lon), top = g.n.idxmax(), g.loc[g.n.idxmax()]
    codes = set(r.loc[(r.glat == lat) & (r.glon == lon), "site"])
    return codes, int(top.trusts), len(g), float(lat), float(lon)
