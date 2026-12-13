"""Fig. 1a (float fig_framework): the sites and the data linked to them.

Unit chart: one glyph per site, in the colours and shapes of the site groups (``_nature.GROUP3``):
11 acute hospitals (ten general and one specialist), 26 other inpatient sites and 40 other
clinical sites, 77 sites in 18 NHS trusts (Results, "Electricity imports at NHS clinical sites").
Rows of the data: meter imports (SENSE, 84 meters; Methods, "Population and electricity
meters"), ERIC 2023/24 to 2025/26 (floor area, annual electricity consumption, combined heat and
power units and, from 2024/25, their output; service classes came from SENSE), the
weekday bank-holiday calendar of England and Wales, 2 m temperature forecasts from the ECMWF
ensemble control run (Methods, "Calendar and temperature forecasts") and daily visit estimates
from mobile phones for 23 sites in 2024 (Methods, "Visits to clinical sites").
"""

import math

import _framework as F
import pandas as pd
from _framework import N

NAME = "meta_framework_a"
GROUPS = [("acute", 11), ("other inpatient", 26), ("other clinical", 40)]
PER_ROW = 20  # glyphs per row
PITCH = 2.3  # glyph spacing (mm)
GROUP_GAP = 1.1  # extra space between groups (mm)
SOURCES = [
    ("Imports", "SENSE, half-hourly, 84 meters"),
    ("Estates", "ERIC 2023/24–2025/26: floor area, CHP"),
    ("Calendar", "weekday bank holidays, England and Wales"),
    ("Temperature", "ECMWF ensemble control run, 2 m"),
    ("Visits", "mobile-phone estimates, 23 sites, 2024"),
]
LINE = 2.9  # line pitch of the source rows (mm)


def main():
    assert sum(n for _, n in GROUPS) == 77
    fig, ax = F.canvas("half", F.ROW["top"])
    F.text(ax, 0, F.ROW["top"] - 0.4, "77 clinical sites in 18 NHS trusts", size=F.LABEL, va="top")

    rows = []
    y = 29.4
    for group, n in GROUPS:
        lines = math.ceil(n / PER_ROW)
        for k in range(n):
            r, c = divmod(k, PER_ROW)
            x = F.GRID_X + PITCH / 2 + c * PITCH
            yy = y - r * PITCH
            m = N.GROUP3_MARKER[group]
            ax.plot(
                x,
                yy,
                marker=m,
                ms=N.MARKER * N.MARKER_SCALE[m],
                color=N.GROUP3[group],
                mec="none",
                ls="none",
                clip_on=False,
            )
            rows.append(dict(group=group, glyph=k + 1, x_mm=round(x, 2), y_mm=round(yy, 2)))
        F.text(
            ax, F.GRID_X - 1.2, y - (lines - 1) * PITCH / 2, f"{n} {group}", ha="right", va="center"
        )
        y -= lines * PITCH + GROUP_GAP

    y = y - 1.6  # first source row
    for name, description in SOURCES:
        F.text(ax, 0, y, name, va="center")
        F.text(ax, F.GRID_X, y, description, va="center")
        last = y
        y -= LINE
    assert last >= 1.0, "source rows overflow the panel"
    N.save(fig, NAME, data=pd.DataFrame(rows))


if __name__ == "__main__":
    main()
