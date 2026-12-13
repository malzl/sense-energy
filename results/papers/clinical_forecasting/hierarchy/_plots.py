"""Shared definitions for anonymous participating-site figures."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[3] / "code/src"))
from matplotlib.lines import Line2D  # noqa: E402

from sense_energy.visualization import style as st  # noqa: E402

st.configure_matplotlib()
SIZES = {
    "2": ("2 sites", st.COLORS["grey"], ":"),
    "3–6": ("3–6 sites", st.COLORS["bluish_green"], "--"),
    "7–16": ("7–16 sites", st.COLORS["blue"], "-"),
}
TARGETS = {
    "half_hour": ("half-hour total", "o", st.COLORS["black"], "white", -0.16),
    "daily_peak": ("daily peak", "s", st.COLORS["blue"], st.COLORS["blue"], 0.16),
}


def save(fig, ax, name, data, handles, labels):
    legend = st.add_bottom_legend(ax, handles=handles, labels=labels, anchor_y=-0.27, bottom=0.28)
    legend.set_bbox_to_anchor((0.5, 0.111), transform=fig.transFigure)
    # Keep nominal panel widths and common bottom margins after tight bounding-box export.
    fig.add_artist(Line2D([0, 1], [0, 1], transform=fig.transFigure, alpha=0, linewidth=0))
    st.save_figure(fig, HERE / name, png_dpi=600, data=data)


def intervals(name, data, rows, label, reference, xlim, ticks):
    fig, ax = st.figure(st.SINGLE_COLUMN)
    fig.subplots_adjust(left=0.30, right=0.968, top=0.964)
    st.reference_line(ax, reference, axis="x")
    handles, labels = [], []
    for key, (title, marker, color, face, dy) in TARGETS.items():
        vals = data[data.target == key].set_index("group").loc[list(rows)]
        point = vals.estimate.to_numpy()
        line = ax.errorbar(
            point,
            np.arange(len(rows)) + dy,
            xerr=np.stack([point - vals.lo, vals.hi - point]),
            fmt=marker,
            ms=st.MARKER_SIZE,
            mfc=face,
            mec=color,
            mew=0.85,
            ecolor=color,
            elinewidth=st.LINEWIDTH["secondary"],
            capsize=0,
            zorder=3,
        )
        handles.append(line[0])
        labels.append(title)
    ax.set_yticks(np.arange(len(rows)), list(rows.values()))
    ax.set_ylim(len(rows) - 0.5, -0.5)
    ax.tick_params(axis="y", length=0)
    ax.set_xlim(*xlim)
    ax.set_xticks(ticks)
    ax.set_xlabel(label)
    ax.grid(True, axis="x", linewidth=st.GRID_LINEWIDTH, alpha=st.GRID_ALPHA)
    out = data.copy()
    out["group"] = out.group.map(rows).str.replace("\n", " ")
    assert pd.notna(out.group).all()
    save(fig, ax, name, out, handles, labels)
