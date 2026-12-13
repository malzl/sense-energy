"""One panel of paired CRPS differences for the two temperature comparisons.

Run temperature.py before this script. All forecasts are from the same pretrained
model. Grey marks the basic comparator and blue the seasonal comparator.
"""

import os
import sys
from pathlib import Path

os.environ["MPLBACKEND"] = "Agg"
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[3] / "code/src"))
from sense_energy.visualization import style as st  # noqa: E402


def main():
    data = pd.read_csv(HERE / "scores.csv")
    data = data[data.criterion.eq("temperature")]
    labels = {
        "all": "all days",
        "middle": "middle range",
        "cold": "cold days",
        "hot": "hot days",
        "cold_spell": "cold spells",
        "hot_spell": "hot spells",
    }
    fig, ax = st.figure(st.SINGLE_COLUMN)
    frames = []
    for arm, ref, dy, colour, symbol in (
        ("calendar", "calendar", -0.145, "grey", "s"),
        ("typical", "typical temperature", 0.145, "blue", "o"),
    ):
        x = (
            data[data.metric.eq("issued_minus_" + arm)]
            .set_index("group")
            .loc[list(labels)]
            .reset_index()
        )
        frames.append(x)
        ax.errorbar(
            x.estimate,
            np.arange(len(x)) + dy,
            xerr=np.vstack([x.estimate - x.lo, x.hi - x.estimate]),
            fmt=symbol,
            color=st.COLORS[colour],
            mec=st.COLORS[colour],
            mfc="white" if arm == "calendar" else st.COLORS[colour],
            mew=st.AXIS_LINEWIDTH,
            ms=st.MARKER_SIZE,
            capsize=0,
            zorder=3,
            elinewidth=st.LINEWIDTH["secondary"],
            label=f"vs {ref}",
        )
    ax.set_yticks(np.arange(len(labels)), list(labels.values()))
    ax.set_ylim(len(labels) - 0.5, -0.5)
    ax.tick_params(axis="y", length=0)
    left = np.floor(pd.concat(frames).lo.min() / 0.2) * 0.2
    ax.set_xlim(left - 0.04, 0.04)
    ax.set_xticks(np.linspace(left, 0, 1 + round(-left / 0.2)))
    ax.set_xlabel("Change in CRPS (percentage points)")
    ax.grid(True, axis="x", linewidth=st.GRID_LINEWIDTH, alpha=st.GRID_ALPHA)
    st.reference_line(ax, 0, axis="x")
    leg = st.add_bottom_legend(ax, anchor_y=-0.26, bottom=0.29)
    leg.set_bbox_to_anchor((0.5, 0.105), transform=fig.transFigure)
    fig.subplots_adjust(left=0.235, right=0.96, top=0.96)
    fig.add_artist(Line2D([0, 1], [0, 1], transform=fig.transFigure, alpha=0, linewidth=0))
    st.save_figure(fig, HERE / "temperature_crps", data=pd.concat(frames, ignore_index=True))


if __name__ == "__main__":
    main()
