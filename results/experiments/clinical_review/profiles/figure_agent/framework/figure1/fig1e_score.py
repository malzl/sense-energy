"""Fig. 1e: how each forecast is scored, and which information the comparisons add.

Right: one continuous ranked probability score (CRPS, kWh, ``crps_kwh`` from all 13 levels) per
half-hour of Thursday 9 October 2025 for the forecast in d, directly below Thursday: the axes
occupy exactly the Thursday third of d's time axis (same left margin and width in mm).

Left, under the history of d: the comparison design as a small matrix. Rows are information;
columns are forecasts. The first three columns are nested (meter history; with bank holidays;
with bank holidays and a temperature forecast). After a gap, two columns stand for separate
comparisons: earlier visits (31 sites in 15 trusts) and information from other sites. They mark
only the information tested (open cell), because their other inputs differ from the nested chain
(Methods), so no column implies that one model received everything.

The rule "lower CRPS means a better forecast" and the meaning of the cells go in the caption
(house rule: no notes in the artwork). ``weather_gain_kwh`` is not drawn (brief: leave it out if
it competes with the example).
"""

import numpy as np
import pandas as pd
from _fig1 import AXIS_W, FRAMEWORK, FULL, LEFT, F, N, axes_mm, figure
from matplotlib.patches import Rectangle

NAME = "fig1e_score"
HEIGHT = 31.0
AX_BOTTOM, AX_H = 9.0, 19.0  # mm, strip axes
D_DAYS = 3  # days on d's axis (Tuesday to Friday)
ROWS = ["Meter history", "Bank holidays", "Temperature forecast", "Earlier visits", "Other sites"]
# Columns: cell state per row: "used", "tested" (separate comparison) or "" (not part of it).
COLUMNS = [
    ["used", "", "", "", ""],
    ["used", "used", "", "", ""],
    ["used", "used", "used", "", ""],
    None,  # gap between the nested forecasts and the separate comparisons
    ["", "", "", "tested", ""],
    ["", "", "", "", "tested"],
]
CELL = 3.0  # mm
PITCH = 3.9  # mm between cell centres
LABEL_RIGHT = LEFT + 46.0  # row labels end here (mm): the matrix sits mid-way under the history


def matrix(ax):
    """Draw the comparison matrix on a millimetre canvas; return its rows for the data file."""
    rows = []
    top = AX_BOTTOM + AX_H / 2 + 2 * PITCH  # five rows centred on the strip axes
    x_first = LABEL_RIGHT + 1.2 + CELL / 2
    for i, name in enumerate(ROWS):
        y = top - i * PITCH
        F.text(ax, LABEL_RIGHT, y, name, ha="right", va="center")
        for j, col in enumerate(COLUMNS):
            if col is None:
                continue
            x = x_first + j * PITCH
            state = col[i]
            if state == "used":
                kw = dict(fc=F.INK, ec="none")
            elif state == "tested":
                kw = dict(fc="white", ec=F.INK, lw=N.LW["axis"])
            else:
                kw = dict(fc="white", ec=F.LIGHT_RULE, lw=N.LW["reference"] * 0.8)
            ax.add_patch(Rectangle((x - CELL / 2, y - CELL / 2), CELL, CELL, zorder=2, **kw))
            rows.append(
                dict(part="matrix", row=name, column=j + 1 - (j > 3), state=state or "not part")
            )
    return rows


def main():
    d = pd.read_csv(FRAMEWORK / "forecast_example.csv")
    target = d[d.role.eq("target")].sort_values("slot")
    assert len(target) == 48 and round(target.crps_kwh.max(), 3) == 0.955

    fig = figure(FULL, HEIGHT)
    canvas = fig.add_axes([0, 0, 1, 1])
    canvas.set_xlim(0, FULL)
    canvas.set_ylim(0, HEIGHT)
    canvas.axis("off")
    rows = matrix(canvas)

    # Score strip under Thursday: the last third of d's axis.
    day_w = AXIS_W / D_DAYS
    ax = axes_mm(fig, LEFT + 2 * day_w, AX_BOTTOM, day_w, AX_H)
    N.style_axis(ax)
    hours = target.slot.to_numpy() / 2 + 0.25
    ax.bar(hours, target.crps_kwh, width=0.36, color=N.ROLE["foundation"], lw=0, zorder=2)
    ax.set_xlim(0, 24)
    ax.set_xticks([0, 6, 12, 18, 24])
    ax.set_xticklabels(["00:00", "06:00", "12:00", "18:00", "24:00"])
    ax.set_ylim(0, 1.0)
    ax.set_yticks([0, 0.5, 1.0])
    ax.set_yticklabels(["0", "0.5", "1.0"])
    ax.set_ylabel("CRPS (kWh)")
    ax.set_xlabel("Local time on Thursday 9 October 2025")
    assert np.isclose(ax.get_position().x0 * FULL, LEFT + 2 * AXIS_W / 3)

    data = pd.concat(
        [
            pd.DataFrame(rows),
            target[["date", "slot", "start_local", "observed_kwh", "q50_kwh", "crps_kwh"]].assign(
                part="strip"
            ),
        ],
        ignore_index=True,
    )
    N.save(fig, NAME, data=data)


if __name__ == "__main__":
    main()
