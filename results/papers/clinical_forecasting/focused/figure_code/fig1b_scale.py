"""Fig. 1b: mean power imported from the grid by clinical use (one point per site).

Data: the frozen ``figures/fig1b_scale_data.csv`` of the draft (mean import over 1 June 2023 to
31 May 2025 in kW, clinical use, on-site combined heat and power). Rows in the fixed order of the
register's uses; colours and symbols by the three site groups of the paper (acute; community
hospitals, mental health and mixed or other inpatient care = other inpatient; other clinical).
Sites with combined heat and power are open symbols.

Overlapping points are displaced vertically by a deterministic rule drawn at print size: points
in order of import take the first free lane (0, -1, +1, -2, +2, ...) in which no earlier point lies
within one marker diameter plus a small gap. The old panel's own offsets are not reused because
the marker size and the axis length changed.
"""

import _descriptive as D
import numpy as np
import pandas as pd
from _descriptive import N
from matplotlib.legend_handler import HandlerTuple
from matplotlib.lines import Line2D

USES = ["acute", "community inpatient", "mental health", "other inpatient", "non-inpatient"]
GROUP = {
    "acute": "acute",
    "community inpatient": "other inpatient",
    "mental health": "other inpatient",
    "other inpatient": "other inpatient",
    "non-inpatient": "other clinical",
}
NAME = {
    "acute": "Acute hospital",
    "community inpatient": "Community hospital",
    "mental health": "Mental health",
    "other inpatient": "Mixed or other\ninpatient care",
    "non-inpatient": "Other clinical",
}
XLIM = (0.2, 3000.0)
GAP_MM = 0.25  # clearance between neighbouring markers (mm)


def lanes(x_mm: np.ndarray, diameter: float) -> np.ndarray:
    """Vertical lane of each point (0, -1, +1, -2, ...) so that no two points in a lane overlap."""
    order = np.argsort(x_mm, kind="stable")
    lane = np.zeros(len(x_mm), dtype=int)
    placed: dict[int, list[float]] = {}
    for i in order:
        for k in (0, -1, 1, -2, 2, -3, 3):
            if all(abs(x_mm[i] - x) >= diameter + GAP_MM for x in placed.get(k, [])):
                lane[i] = k
                placed.setdefault(k, []).append(x_mm[i])
                break
        else:  # pragma: no cover - never reached with 40 points per row
            raise RuntimeError("no free lane")
    return lane


def main():
    data = pd.read_csv(D.FROZEN / "fig1b_scale_data.csv")
    assert set(data.use) == set(USES) and len(data) == 77
    fig, ax = N.panel("half", D.ROW["fig1_top"], left=D.LEFT_CATEGORIES, legend_rows=1)
    N.style_axis(ax, grid="x")
    ax.set_xscale("log")
    ax.set_xlim(*XLIM)

    # Print geometry: mm per decade along x and per row along y.
    w, h = fig._nature_size
    m = fig._nature_margins
    ax_w, ax_h = w - m["left"] - m["right"], h - m["top"] - m["bottom"]
    mm_per_decade = ax_w / np.log10(XLIM[1] / XLIM[0])
    mm_per_row = ax_h / len(USES)
    diameter = N.MARKER * 25.4 / 72  # marker size in points -> mm

    rows, labels = [], []
    for r, use in enumerate(USES):
        g = data[data.use.eq(use)].copy()
        group = GROUP[use]
        colour, marker = N.GROUP3[group], N.GROUP3_MARKER[group]
        x_mm = np.log10(g.mean_kw.to_numpy()) * mm_per_decade
        g["lane"] = lanes(x_mm, diameter)
        g["y"] = r + g.lane * (diameter + GAP_MM) / mm_per_row
        for chp in (False, True):
            p = g[g.chp.eq(chp)]
            ax.plot(
                p.mean_kw,
                p.y,
                ls="none",
                marker=marker,
                ms=N.MARKER,
                mfc=N.OPEN_FACE if chp else colour,
                mec=colour,
                mew=N.OPEN_EDGE if chp else 0.0,
                zorder=3,
            )
        labels.append(f"{NAME[use]}\n(n = {len(g)})")
        rows.append(g.assign(row=r, group=group)[["use", "group", "row", "lane", "mean_kw", "chp"]])

    ax.set_yticks(range(len(USES)), labels)
    ax.set_ylim(len(USES) - 0.5, -0.5)
    ax.tick_params(axis="y", length=0)
    ax.spines["left"].set_visible(False)
    D.log_axis(ax.xaxis, 0, 3)
    ax.set_xlabel(N.LABELS["import_kw"])

    # One entry for the open symbols: the three group shapes, open, in their colours.
    open_marks = tuple(
        Line2D(
            [],
            [],
            ls="none",
            marker=N.GROUP3_MARKER[g],
            ms=N.MARKER,
            mfc=N.OPEN_FACE,
            mec=N.GROUP3[g],
            mew=N.OPEN_EDGE,
        )
        for g in N.GROUP3_ORDER
    )
    N.legend_below(
        fig,
        [open_marks],
        ["combined heat and power"],
        handler_map={tuple: HandlerTuple(ndivide=None, pad=0.4)},
        handlelength=3.0,
    )
    N.save(fig, "fig1b_scale", pd.concat(rows, ignore_index=True).round(5))


if __name__ == "__main__":
    main()
