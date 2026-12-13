"""Layout shared by the panels of Fig. 4 (fig_covariates), Fig. 5 (fig_trusts) and the
supplementary temperature figure (temperature_by_history), on top of ``_nature``.

Rows of panels share height and bottom margin, so their axes and legends line up; panels with
categorical row labels (forest plots) take a larger left margin, the same for both forest plots
of Fig. 5 (b, c) so that their rows line up too.

``paired_forest`` draws the two-series forest plots (Fig. 4d: comparator; Fig. 5b, c: target).
The two series are not models, so they carry no model-role colour: one ink, a filled marker for
the main series and an open marker for the contrasting one, 95% intervals as bars without caps.

Added 2026-12-13 (redesign of Fig. 6 and Fig. 5d): ``axes_row`` (several axes in one panel at
fixed mm margins), ``span_xlabel``, ``facet_header``, ``estimate_rows`` and ``row_axis`` for the
target facets of Fig. 6b, c; geometry FIG6_ROW1/2, FACET_*; facet names TARGET_FACETS. The
functions and constants above are unchanged (fig3a, fig3d, temperature_by_history use them).
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
from matplotlib.lines import Line2D

sys.path.insert(0, str(Path(__file__).resolve().parent))
import _nature as N  # noqa: E402

# Row heights (mm) and left margins (mm) of the panels drawn here.
FIG4_ROW1 = 56.0  # a holiday dates | b working week
FIG4_ROW2 = 60.0  # c temperature imports | d temperature CRPS
FIG5_ROW1 = 56.0  # a coincidence (full width)
FIG5_ROW2 = 60.0  # b changes | c coverage
LEFT_FOREST_ONE_LINE = 16.5  # Fig. 4d: one-line row labels
LEFT_FOREST_TWO_LINES = 22.0  # Fig. 5b, c: two-line row labels (same for both panels)


# Marker sizes so that every marker shows the same coloured diameter, MARKER + MARKER_EDGE
# (an edge is stroked half outside and half inside the path): a filled marker with an edge of its
# own colour uses MARKER; one with a white halo is larger by the halo; an open marker is smaller by
# its thicker edge. Triangles and squares are scaled to the area of the circle.
SHAPE_SCALE = {"o": 1.0, "^": 1.2, "s": 0.89, "D": 0.85}


def marker_style(
    filled: bool, color: str = N.PAIR_INK, *, halo: bool = False, marker: str = "o"
) -> dict:
    """Filled marker or open marker (white face, coloured edge). ``halo`` gives a filled marker a
    white hairline edge, which separates overlapping points and points from connecting lines."""
    k = SHAPE_SCALE[marker]
    if filled and halo:
        ms = N.MARKER + 2 * N.MARKER_EDGE
        return dict(marker=marker, ms=k * ms, mfc=color, mec=N.OPEN_FACE, mew=N.MARKER_EDGE)
    if filled:
        return dict(marker=marker, ms=k * N.MARKER, mfc=color, mec=color, mew=N.MARKER_EDGE)
    ms = N.MARKER + N.MARKER_EDGE - N.OPEN_EDGE
    return dict(marker=marker, ms=k * ms, mfc=N.OPEN_FACE, mec=color, mew=N.OPEN_EDGE)


def paired_forest(ax, rows, series, *, reference: float):
    """Forest plot with two series per row, rows top to bottom in the given (fixed) order.

    ``rows``: tick labels, top to bottom. ``series``: two tuples (estimate, lo, hi, filled) in
    legend order, each array in row order; the first series sits above the second in each row.
    Returns the legend handles (marker only).
    """
    y = np.arange(len(rows), dtype=float)
    handles = []
    for (est, lo, hi, filled), dy in zip(series, (-N.DODGE, N.DODGE), strict=True):
        est, lo, hi = (np.asarray(v, dtype=float) for v in (est, lo, hi))
        assert np.all(lo <= est) and np.all(est <= hi)
        style = marker_style(filled)
        ax.errorbar(
            est,
            y + dy,
            xerr=np.vstack([est - lo, hi - est]),
            fmt="none",
            ecolor=N.PAIR_INK,
            elinewidth=N.LW["secondary"],
            capsize=0,
            zorder=2,
        )
        ax.plot(est, y + dy, ls="none", zorder=3, **style)
        handles.append(Line2D([], [], ls="none", **style))
    N.reference(ax, x=reference)
    ax.set_yticks(y, rows)
    ax.set_ylim(len(rows) - 0.5, -0.5)
    ax.tick_params(axis="y", length=0)
    N.style_axis(ax, grid="x")
    return handles


# --------------------------------------------------------------------------- #
# Redesign of 2026-12-13 (user: "too much going on in 6b and c"; "a big fan of distribution
# plots"). Added below; everything above is unchanged and still used by other panels.
# --------------------------------------------------------------------------- #
import matplotlib.pyplot as plt  # noqa: E402

FIG6_ROW1 = 56.0  # a trust distributions (full width)
FIG6_ROW2 = 56.0  # b changes | c coverage, two target facets each
FACET_LEFT = 20.0  # two-line row labels of b and c (same for both, so their rows line up)
FACET_GAP = 4.0  # gap between the two facets of one panel (mm)
FACET_TOP = 4.8  # room above the axes for the facet headers (mm)
# Facet headers of Fig. 6b, c, in this order (the draft's terms: "half-hourly total",
# "coincident peak" = largest of the 48 summed half-hours of a trust).
TARGET_FACETS = {"half_hour": "Half-hourly total", "daily_peak": "Coincident peak"}


def axes_row(
    width,
    height: float,
    n: int,
    *,
    left: float,
    right: float = N.MARGIN["right"],
    top: float = N.MARGIN["top"],
    bottom: float = N.MARGIN["bottom"],
    gap: float = FACET_GAP,
    widths=None,
    legend_rows: int = 0,
):
    """Figure of exact size (mm) with ``n`` axes side by side at fixed margins (mm), y shared.

    ``widths``: relative widths of the axes (default equal). ``legend_rows`` adds room for
    ``N.legend_below`` as in ``N.panel``. Returns (fig, list of axes)."""
    w = N.WIDTHS[width] if isinstance(width, str) else float(width)
    bottom = bottom + legend_rows * N.LEGEND_ROW + (N.LEGEND_GAP if legend_rows else 0.0)
    rel = np.ones(n) if widths is None else np.asarray(widths, dtype=float)
    inner = (w - left - right - gap * (n - 1)) * rel / rel.sum()
    fig = plt.figure(figsize=(w * N.MM, height * N.MM))
    axes, x0 = [], left
    for k in range(n):
        ax = fig.add_axes(
            [x0 / w, bottom / height, inner[k] / w, (height - top - bottom) / height],
            sharey=axes[0] if axes else None,
        )
        axes.append(ax)
        x0 += inner[k] + gap
    fig._nature_margins = dict(left=left, right=right, top=top, bottom=bottom)
    fig._nature_size = (w, height)
    return fig, axes


def span_xlabel(axes, text: str) -> None:
    """One x-axis label centred under a row of axes (set on the first, shifted to the centre)."""
    a, b = axes[0].get_position(), axes[-1].get_position()
    axes[0].set_xlabel(text)
    axes[0].xaxis.label.set_x(((a.x0 + b.x1) / 2 - a.x0) / a.width)


def facet_header(ax, text: str) -> None:
    """Facet header centred above the axes (7 pt, not bold): a column label, not a title."""
    ax.annotate(
        text,
        xy=(0.5, 1.0),
        xycoords="axes fraction",
        xytext=(0, 2.5),
        textcoords="offset points",
        ha="center",
        va="bottom",
        fontsize=N.FONT["label"],
    )


def estimate_rows(ax, est, lo, hi) -> None:
    """One published estimate per row (rows 0, 1, ... top to bottom): white diamond on a black
    95% interval bar (``N.MEAN_MARKER``, ``N.INTERVAL``)."""
    est, lo, hi = (np.asarray(v, dtype=float) for v in (est, lo, hi))
    assert np.all(lo <= est) and np.all(est <= hi)
    for k, (e, a, b) in enumerate(zip(est, lo, hi, strict=True)):
        ax.plot([a, b], [k, k], **N.INTERVAL)
        ax.plot([e], [k], **N.MEAN_MARKER)


def row_axis(ax, labels) -> None:
    """Categorical rows top to bottom with the given tick labels, no y ticks."""
    y = np.arange(len(labels), dtype=float)
    ax.set_yticks(y, labels)
    ax.set_ylim(len(labels) - 0.5, -0.5)
    ax.tick_params(axis="y", length=0)
