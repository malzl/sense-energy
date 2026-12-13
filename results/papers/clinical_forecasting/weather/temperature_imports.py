"""One panel of site-level imports relative to calendar-matched comparison days.
Run temperature.py before this script. Uses the repository's weather colours.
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
    data = pd.read_csv(HERE / "profiles.csv")
    fig, ax = st.figure(st.SINGLE_COLUMN)
    for group, colour, linestyle in (("cold", "blue", "-"), ("hot", "vermillion", "--")):
        x = data[data.group == group]
        t = (x.slot + 0.5) / 2
        ax.fill_between(t, x.q25, x.q75, color=st.COLORS[colour], alpha=st.BAND_ALPHA, linewidth=0)
        ax.plot(
            t,
            x["median"],
            color=st.COLORS[colour],
            linestyle=linestyle,
            lw=st.LINEWIDTH["primary"],
            label=f"{group} days",
        )
    ax.set_xlim(0, 24)
    ax.set_xticks(np.arange(0, 25, 6), [f"{i:02d}:00" for i in range(0, 25, 6)])
    ax.set_xlabel("Local time")
    ax.set_ylabel("Import difference (% of site mean)")
    ax.set_ylim(-6, 31)
    ax.set_yticks(np.arange(-5, 31, 5))
    assert data.q25.min() >= -6 and data.q75.max() <= 31
    st.reference_line(ax, 0)
    st.add_bottom_legend(ax, anchor_y=-0.26, bottom=0.29)
    fig.subplots_adjust(left=0.16, right=0.94, top=0.96)
    fig.add_artist(Line2D([0, 1], [0, 1], transform=fig.transFigure, alpha=0, linewidth=0))
    st.save_figure(fig, HERE / "temperature_imports", data=data)


if __name__ == "__main__":
    main()
