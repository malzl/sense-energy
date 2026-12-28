"""Shared layout, data and marks of Figure 2 for the user's plan of 22 December 2026.

    a  day-type profiles by site group (lead panel, 168 mm; old 2c)
    b  mean grid demand by site type (54 mm; old 2a)  c  against floor area (54 mm; old 2d)
    d  against agreed electrical capacity (54 mm; new, from old 2e's data)
       one key for b-d (168 mm): site type (colour and shape) and CHP state (ring, fill, open)
    e  reserved, full width (content not yet chosen by the user)

The map (old 2b) is gone; Fig. 1a carries the England map. b, c and d share one vertical axis
(mean grid demand, kW, log, 0.2-3,000) with identical axes boxes, so a site sits at the same height
in all three.

Data: the per-site join of the earlier proof (``../../figure2/_fig2.sites``, imported read-only;
it asserts every count and reproduces the frozen data of the original panels). It is slow
(``estate_patterns.observed``), so its result is cached in ``./private`` (directory 700, files
600, never shared). Public ``out/*_data.csv`` files hold aggregates only.

Style: the draft's ``_nature`` and ``_descriptive`` (read-only). ``N.OUT`` is redirected to
``./out`` after the old helper (which points it at its own folder) has been imported.
"""

from __future__ import annotations

import importlib.util
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
OLD = HERE.parents[1] / "figure2"  # earlier proof, read-only
PRIVATE = HERE / "private"
OUT = HERE / "out"

_spec = importlib.util.spec_from_file_location("old_fig2", OLD / "_fig2.py")
old = importlib.util.module_from_spec(_spec)
sys.modules["old_fig2"] = old
_spec.loader.exec_module(old)

D, N = old.D, old.N
N.OUT = OUT  # the old helper set it to its own out/; keep the earlier panels untouched

FULL, THIRD = N.WIDTHS["full"], N.WIDTHS["third"]
TEXT, LABEL = N.FONT["tick"], N.FONT["label"]  # 6.5 pt names and ticks, 7 pt axis labels
LABELS = dict(old.LABELS)
GROUP_NAME = old.GROUP_NAME
CHP_STATES = old.CHP_STATES

# Sizes (mm).
A_HEIGHT = 68.0
ROW_HEIGHT = 50.0  # b, c, d
ROW_MARGINS = dict(left=13.0, right=2.5, top=2.0, bottom=10.0)  # identical axes boxes in b-d
KEY_HEIGHT = 9.5

# Shared vertical axis of b-d.
KW_LIM = (0.2, 3000.0)
KW_DECADES = (0, 3)

# CHP marks (the encoding agreed for Figs 2 and 5).
RING = dict(marker="o", mfc="none", mec="#3A3A3A", mew=0.5)  # dark ring = reported units
RING_SIZE = 7.2  # points; group symbols are 3.5 pt
CHP_NAMES = {
    "Reported units": "CHP units reported",
    "Reported zero": "Zero CHP units reported",
    "Unknown": "CHP status unknown",
}
PT = 25.4 / 72  # mm per point


def private_dir() -> Path:
    PRIVATE.mkdir(exist_ok=True)
    os.chmod(PRIVATE, 0o700)
    return PRIVATE


def private_csv(frame: pd.DataFrame, name: str) -> Path:
    """Per-site plotted values (no identifiers), kept on this machine only."""
    path = private_dir() / f"{name}.csv"
    frame.to_csv(path, index=False)
    os.chmod(path, 0o600)
    return path


def sites(refresh: bool = False) -> pd.DataFrame:
    """The per-site table of ``old.sites`` (roster order), cached in ./private."""
    path = PRIVATE / "sites.csv"
    if refresh or not path.exists():
        s = old.sites()
        private_csv(s, "sites")
    s = pd.read_csv(path)
    assert len(s) == 77
    assert s.group.value_counts().to_dict() == {
        "other clinical": 40,
        "other inpatient": 26,
        "acute": 11,
    }
    assert s.chp.value_counts().reindex(CHP_STATES).tolist() == [11, 46, 20]
    return s


def capacity(s: pd.DataFrame) -> pd.DataFrame:
    """Sites with positive agreed capacity (the checks of the earlier proof)."""
    return old.capacity(s)


def row_panel():
    """One of b, c, d: 54 x 50 mm with the shared margins, styled, kW on a log vertical axis."""
    fig, ax = N.panel("third", ROW_HEIGHT, **ROW_MARGINS)
    N.style_axis(ax)
    ax.set_yscale("log")
    ax.set_ylim(*KW_LIM)
    D.log_axis(ax.yaxis, *KW_DECADES)
    ax.set_ylabel(LABELS["kw"], fontsize=LABEL, labelpad=2)
    return fig, ax


def mm_scale(fig, ax):
    """(mm per x unit or decade, mm per y decade) of an axes of known size."""
    w, h = fig._nature_size
    pos = ax.get_position()
    return pos.width * w, pos.height * h


def marker_size(group: str) -> float:
    m = N.GROUP3_MARKER[group]
    return N.MARKER * N.MARKER_SCALE[m]


def radius_mm(group: str, state: str) -> float:
    """Half the visible extent of a mark (ring for reported units)."""
    size = RING_SIZE if state == "Reported units" else marker_size(group)
    return size * PT / 2


def mark(ax, x, y, group, state, **kw):
    """Group symbol (colour and shape) in its CHP state; ring under the symbol."""
    m = N.GROUP3_MARKER[group]
    colour = N.GROUP3[group]
    if state == "Reported units":
        ax.plot(x, y, ls="none", ms=RING_SIZE, **RING, **kw)
    open_ = state == "Unknown"
    ax.plot(
        x,
        y,
        ls="none",
        marker=m,
        ms=marker_size(group),
        mfc=N.OPEN_FACE if open_ else colour,
        mec=colour,
        mew=N.OPEN_EDGE if open_ else 0.0,
        **kw,
    )


def handle(group, state):
    """Legend handle parts of ``mark``."""
    from matplotlib.lines import Line2D

    m = N.GROUP3_MARKER[group]
    colour = N.GROUP3[group]
    parts = []
    if state == "Reported units":
        parts.append(Line2D([], [], ls="none", ms=RING_SIZE, **RING))
    open_ = state == "Unknown"
    parts.append(
        Line2D(
            [],
            [],
            ls="none",
            marker=m,
            ms=marker_size(group),
            mfc=N.OPEN_FACE if open_ else colour,
            mec=colour,
            mew=N.OPEN_EDGE if open_ else 0.0,
        )
    )
    return tuple(parts)


# Drawing order: squares first, triangles on top (visibility only, as the original panels).
DRAW_ORDER = ["other inpatient", "acute", "other clinical"]


def scatter(ax, frame, xcol):
    """Marks of ``frame`` at (xcol, mean_kw) by group and CHP state."""
    for z, group in enumerate(DRAW_ORDER):
        for state in CHP_STATES:
            p = frame[frame.group.eq(group) & frame.chp.eq(state)]
            if len(p):
                mark(ax, p[xcol], p.mean_kw, group, state, zorder=3 + z)


def summary(frame: pd.DataFrame, value: str, extra: list[str] | None = None) -> pd.DataFrame:
    """Aggregate export: per group, n, CHP counts and quantiles of the plotted values."""
    rows = []
    cols = [value] + (extra or [])
    for group in N.GROUP3_ORDER:
        g = frame[frame.group.eq(group)]
        row = {"group": group, "n_sites": len(g)}
        for state in CHP_STATES:
            row["chp_" + state.lower().replace(" ", "_")] = int(g.chp.eq(state).sum())
        for c in cols:
            q = np.quantile(g[c], [0.25, 0.5, 0.75])  # no min or max: those are single sites
            for k, v in zip(["p25", "median", "p75"], q, strict=True):
                row[f"{c}_{k}"] = float(f"{v:.3g}")
        rows.append(row)
    return pd.DataFrame(rows)


def spearman(x, y) -> float:
    rx, ry = pd.Series(x).rank(), pd.Series(y).rank()
    return float(np.corrcoef(rx, ry)[0, 1])


if __name__ == "__main__":
    t = sites(refresh="--refresh" in sys.argv)
    print(t.drop(columns=["use"]).describe().round(2).to_string())
