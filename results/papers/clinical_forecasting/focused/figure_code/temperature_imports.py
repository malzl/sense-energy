"""Fig. 4c: imports on cold and hot days relative to nearby days with moderate forecasts, by time.

Data (frozen, not recomputed): ``weather/temperature_imports_data.csv`` of the draft (written by
``weather/temperature_imports.py`` from ``weather/profiles.csv``): for cold and hot days, per
half-hour of local time (``slot`` 0-47, ``start``), the median and interquartile range across
sites of the difference between observed imports and imports on nearby days of the same weekday
with more moderate temperature forecasts, in % of the site's mean half-hourly import during
estimation (cold: 1,658 site-days at 75 sites; hot: 2,414 site-days at 76 sites).

Encoding: the two interquartile bands are wide and overlap in daytime, so the panel stacks the two
day types on one time axis and one difference scale (cold above, hot below; a single y-axis label
for both). Each half-hour is drawn at its centre. TEMPERATURE colours; median line and shaded
interquartile range; dashed line: no difference; light vertical grid every six hours to compare
the timing of the two peaks.
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import _fig45 as F  # noqa: E402
import _nature as N  # noqa: E402

ORDER = ["cold", "hot"]
LEGEND = {"cold": "cold days", "hot": "hot days"}
GAP = 3.0  # mm between the two facets
YLIM = (-5.0, 29.0)
GRID_HOURS = (6, 12, 18)
RIGHT = 4.5  # mm: room for the last time label, 24:00, centred on the axis end


def main():
    data = pd.read_csv(N.DRAFT / "weather/temperature_imports_data.csv")
    data["hour"] = (data.slot + 0.5) / 2
    assert data.groupby("group").size().to_dict() == {"cold": 48, "hot": 48}
    assert data.q25.min() > YLIM[0] and data.q75.max() < YLIM[1]

    fig, ax0 = N.panel("half", F.FIG4_ROW2, right=RIGHT, legend_rows=1)
    pos = ax0.get_position()
    ax0.remove()
    w, h = fig._nature_size
    gap = GAP / h
    height = (pos.height - gap) / 2
    axes = {
        "cold": fig.add_axes([pos.x0, pos.y0 + height + gap, pos.width, height]),
        "hot": fig.add_axes([pos.x0, pos.y0, pos.width, height]),
    }
    handles = []
    for g in ORDER:
        ax, d, colour = axes[g], data[data.group.eq(g)], N.TEMPERATURE[g]
        N.style_axis(ax)
        for t in GRID_HOURS:  # interior gridlines only: lines at 00:00 and 24:00 would frame
            ax.axvline(t, zorder=0, **N.GRID)
        N.reference(ax, y=0)
        ax.fill_between(
            d.hour, d.q25, d.q75, color=colour, alpha=N.BAND_ALPHA, linewidth=0, zorder=2
        )
        ax.plot(d.hour, d["median"], color=colour, lw=N.LW["primary"], zorder=3)
        ax.set_xlim(0, 24)
        ax.set_xticks(np.arange(0, 25, 6))
        ax.set_ylim(*YLIM)
        ax.set_yticks([0, 10, 20])
        handles.append(
            (
                Patch(facecolor=colour, alpha=N.BAND_ALPHA, linewidth=0),
                Line2D([], [], color=colour, lw=N.LW["primary"]),
            )
        )
    axes["cold"].tick_params(axis="x", labelbottom=False)
    axes["hot"].set_xticks(np.arange(0, 25, 6), [f"{t:02d}:00" for t in range(0, 25, 6)])
    axes["hot"].set_xlabel(N.LABELS["local_time"])
    # One y-axis label centred on both facets (its horizontal place stays automatic).
    axes["cold"].set_ylabel(N.LABELS["import_difference"])
    axes["cold"].yaxis.label.set_y(-gap / 2 / height)
    N.legend_below(fig, handles, [LEGEND[g] for g in ORDER])

    out = data[
        [
            "group",
            "slot",
            "start",
            "hour",
            "q25",
            "median",
            "q75",
            "sites",
            "trusts",
            "matched_days",
            "dates",
        ]
    ]
    N.save(fig, "temperature_imports", data=out)
    peaks = data.loc[data.groupby("group")["median"].idxmax(), ["group", "start", "median"]]
    print(peaks.to_string(index=False))


if __name__ == "__main__":
    main()
