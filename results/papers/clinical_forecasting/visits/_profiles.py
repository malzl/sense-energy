"""Shared publication style for paired 2024 visit profiles, rendered by two panel scripts."""

import sys
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[3] / "code/src"))

from sense_energy.visualization import style as st  # noqa: E402

# The study's Figure 1 uses blue for mobile visits and black for observed grid imports.
LINES = (
    ("visits", "recorded visits", st.FOOTFALL_TERM_COLORS["own footfall"], "o"),
    ("import", "grid import", st.ROLE_COLORS["reference"], "s"),
)


def panel(name, xlabel):
    data = pd.read_csv(HERE / f"{name}_data.csv")
    x = np.arange(len(data))
    fig, ax = st.figure(st.SINGLE_COLUMN)
    st.reference_line(ax, 100)
    for col, label, color, marker in LINES:
        ax.fill_between(
            x,
            data[f"{col}_p25_pct"],
            data[f"{col}_p75_pct"],
            linewidth=0,
            color=color,
            alpha=st.BAND_ALPHA,
        )
        ax.plot(
            x,
            data[f"{col}_median_pct"],
            label=label,
            color=color,
            marker=marker,
            markeredgecolor="white",
            linewidth=st.LINEWIDTH["primary"],
        )
    ax.set_xticks(x, data.period)
    ax.set_xlim(-0.4, len(x) - 0.6)
    ax.set_ylim(35, 165)
    ax.set_yticks(np.arange(40, 161, 20))
    ax.set_ylabel("Daily mean (% of site weekday mean)")
    ax.set_xlabel(xlabel)
    st.add_bottom_legend(ax, anchor_y=-0.235, bottom=0.265)
    fig.subplots_adjust(left=0.16, right=0.975, top=0.975)
    # Preserve equal physical panel size and place the required supplier credit in each
    # export without placing a long acknowledgement in the axes. See README for the full text.
    assert data.attribution.eq(data.attribution.iloc[0]).all()
    credit = data.attribution.iloc[0]
    with mpl.rc_context({"savefig.bbox": None}):
        fig.savefig(
            HERE / f"{name}.pdf",
            transparent=True,
            metadata={"Subject": credit, "CreationDate": None, "ModDate": None},
        )
        fig.savefig(
            HERE / f"{name}.png",
            dpi=600,
            facecolor="white",
            transparent=False,
            metadata={"Description": credit},
        )
    plt.close(fig)
    print(HERE / f"{name}.pdf", HERE / f"{name}.png")
