"""Figure 4 layout and data (brief ``../README.md``, "Figure 4"); shared code in ``../_current_fig45.py``.

    a  mean CRPS with 95% confidence intervals, days 1-7 after issue      168 x 58 mm
    b  MAE of the median forecast | c  80% coverage and width | d  quantile reliability
                                                              three 54 x 52 mm panels

Lead day k is the 24-hour window of leads (24(k-1) + 0.5) to 24k hours after the 16:30 issue.
Daily issue: 399 issues, 31 March 2025 to 7 May 2026, 9,584,082 eligible errors per method.
"""

from __future__ import annotations

import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.dont_write_bytecode = True

from _current_fig45 import (  # noqa: E402,F401
    DAYS,
    ERRORS,
    FULL,
    LABEL,
    MEAN_DEMAND,
    METHODS,
    THIRD,
    N,
    axes_mm,
    cadence,
    close,
    data_dir,
    figure,
    method_line,
    method_marker,
    np,
    pd,
    read,
    use_out,
)

use_out(HERE)
ROW_H = 52.0  # common height of b, c and d (mm)
AX_ROW = dict(x=12.5, y=10.0, w=THIRD - 12.5 - 2.5, h=ROW_H - 10.0 - 2.5)  # aligned axes of b-d
DAY_LABEL = "Day after issue"
# Brief check table (daily issue): day-1 CRPS, day-7 CRPS, weekly 80% coverage, weekly width.
CHECK_24H = {
    "cpu_lastweek": (15.66, 15.70, 76.59, 55.35),
    "cpu_ewma": (14.71, 14.68, 72.49, 48.85),
    "cpu_uni": (11.66, 13.66, 75.47, 45.49),
    "large": (8.01, 10.98, 82.68, 45.29),
}


def scores(cad: str) -> pd.DataFrame:
    s = read(data_dir(cad) / "fig4abc_scores.csv", cad)
    keys = [m[0] for m in METHODS]
    assert set(s.method) == set(keys), sorted(set(s.method))
    assert s.levels.eq(103).all()
    for key in keys:
        assert sorted(s[s.method == key].lead_window) == sorted(DAYS + ["week"]), key
        if cad in ERRORS:  # brief: 9,584,082 (daily) and 38,237,341 (six-hourly) per method
            week = s[(s.method == key) & (s.lead_window == "week")].forecasts.iloc[0]
            assert week == ERRORS[cad], (key, week)
    if cad == "24h":
        for key, (d1, d7, cov, width) in CHECK_24H.items():
            r = s[s.method == key].set_index("lead_window")
            assert close(r.crps_pct["day_1"], d1) and close(r.crps_pct["day_7"], d7), key
            assert close(r.coverage80_pct["week"], cov) and close(r.width80_pct["week"], width), key
        large = s[s.method == "large"].set_index("lead_window")
        assert [round(large.loc["day_1", c], 2) for c in ("crps_pct", "lo95", "hi95")] == [
            8.01,
            7.75,
            8.28,
        ]
        assert [round(large.loc["day_7", c], 2) for c in ("crps_pct", "lo95", "hi95")] == [
            10.98,
            10.48,
            11.64,
        ]
    return s


def by_day(s: pd.DataFrame, key: str) -> pd.DataFrame:
    d = s[(s.method == key) & s.lead_window.isin(DAYS)].copy()
    d["day"] = d.lead_window.str[4:].astype(int)
    return d.sort_values("day")


def row_panel():
    fig = figure(THIRD, ROW_H)
    ax = axes_mm(fig, **AX_ROW)
    N.style_axis(ax)
    return fig, ax
