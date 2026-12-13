"""Names, orders and loaders shared by the panels of Figure 5 (special days, hierarchy, space).

Only what more than one panel needs, so that the panels agree: the forecast variants of the
special-day study, the trust-level methods of the coherent hierarchy, and the drawing of a row of
estimates with intervals. Colours and markers follow the roles of ``_paper``; sizes and fonts come
from the project style helper.

Variants that share a model share its colour and differ by marker fill (points) or line style
(lines): Chronos-3 Large without an input is filled and solid, with the bank-holiday flag open and
dashed (the specification allows a line style where colour cannot separate two series).
"""

import _paper as P
import numpy as np
import pandas as pd
from matplotlib.patches import Rectangle

CALENDAR = P.STUDY / "chronos3_calendar"
COHERENT = P.STUDY / "chronos3/large/hierarchy/probabilistic"
LEVELS = [0.05, 0.1, 0.2, 0.25, 0.3, 0.4, 0.5, 0.6, 0.7, 0.75, 0.8, 0.9, 0.95]
MEDIAN = LEVELS.index(0.5)

# Kind of day in the special-day study -> tick label; fixed order.
DAY_KINDS = {
    "bank holiday": "Bank\nholiday",
    "day after a bank holiday": "Day after a\nbank holiday",
    "Christmas period": "Christmas\nperiod",
    "ordinary day": "Ordinary\nday",
}

_BLUE = P.ROLE_COLORS["foundation"]
# Variant of the special-day study -> (name, colour, marker, filled); the paper's order, simple to
# complex. The quantile average takes the foundation colour: it adjusts the Chronos-3 Large
# forecast.
VARIANTS = {
    "sunday": ("Six-Sunday prior", P.ROLE_COLORS["rule"], "o", True),
    "tree_calendar": ("LightGBM, meter\nand calendar", P.ROLE_COLORS["trained"], "s", True),
    "chronos2": (P.MODELS["chronos2_c8192"][0], _BLUE, P.MODELS["chronos2_c8192"][2], True),
    "uni": (P.MODELS["large_c32768"][0], _BLUE, P.MODELS["large_c32768"][2], True),
    "pool": ("Chronos-3 Large averaged\nwith six-Sunday prior", _BLUE, "D", False),
    "flag": ("Chronos-3 Large with\nbank-holiday flag", _BLUE, P.MODELS["large_c32768"][2], False),
}

# Trust-level method of the coherent hierarchy -> row label; fixed order.
TRUST_METHODS = {
    "bu_independent": "Sum of meters,\nindependent draws",
    "bu_site_days": "Sum of meters, each\nsite's own past day",
    "bu_shared_day": "Sum of meters,\none shared past day",
    "mint_shrink": "MinT-shrink",
    "direct_peak": "Direct forecast\nof the peak",
}


def full_canvas(fig):
    """Keep the whole canvas in the exported files.

    The export crops to the drawn artists, so panels with different labels would get different
    sizes and scale differently at one LaTeX width. An invisible frame on the canvas gives every
    panel of the figure the same size; the margins are then set in each script.
    """
    fig.add_artist(Rectangle((0, 0), 1, 1, transform=fig.transFigure, fill=False, edgecolor="none"))


def marker_style(color, marker, filled):
    """Keyword arguments of one estimate: marker of the specification, open or filled.

    Exception recorded here: an open marker has a 1 pt edge and is 0.5 pt larger, because the
    0.5 pt edge of the specification does not show as a ring at the printed size.
    """
    return dict(
        marker=marker,
        color=color,
        markerfacecolor=color if filled else "white",
        markeredgecolor=color,
        markersize=P.st.MARKER_SIZE + (0 if filled else 0.5),
        markeredgewidth=P.st.MARKER_EDGE if filled else 1.0,
        linestyle="none",
    )


def estimate_rows(ax, frame, color=_BLUE):
    """Draw one row for each estimate, top to bottom in the order of ``frame``.

    ``frame`` has the columns label, value, lo, hi (95% interval) and, optionally, color, marker
    and filled. The row labels become the y tick labels; no legend is needed.
    """
    rows = np.arange(len(frame))
    for y, r in zip(rows, frame.itertuples(index=False), strict=True):
        tone = getattr(r, "color", color)
        ax.plot(
            [r.lo, r.hi],
            [y, y],
            color=tone,
            linewidth=P.st.LINEWIDTH["secondary"],
            solid_capstyle="butt",
            zorder=2,
        )
        ax.plot(
            [r.value],
            [y],
            zorder=3,
            **marker_style(tone, getattr(r, "marker", "o"), getattr(r, "filled", True)),
        )
    ax.set_yticks(rows, frame.label)
    ax.set_ylim(len(frame) - 0.5, -0.5)
    ax.tick_params(axis="y", length=0)


def calendar_inputs():
    """Keys and readings of the special-day study (one-day-ahead forecasts, 610 site-days)."""
    with np.load(CALENDAR / "inputs.npz", allow_pickle=True) as archive:
        return {k: archive[k] for k in archive.files}


def calendar_forecasts(variant, rows):
    """The 13 quantiles of Chronos-3 Large for each site-day: (rows, 50 half-hours, 13)."""
    grid = np.full((rows, 50, len(LEVELS)), np.nan)
    for path in sorted((CALENDAR / variant).glob("*.npz")):
        with np.load(path) as chunk:
            lo = int(chunk["lo"])
            grid[lo : lo + len(chunk["raw"])] = chunk["raw"]
    return np.sort(grid, axis=-1)


def bank_holiday_profile():
    """Mean reading and mean forecast median at each local half-hour of the bank-holiday site-days.

    Each site-day is scaled by the mean of its readings on the forecast day, so every site-day has
    equal weight. Half-hours without an original reading are left out of all three series. The
    half-hour is the wall-clock stamp of the meter (never converted). The forecast day of the
    design starts at 23:00 on the eve in summer time, so on those holidays the last two half-hours
    of the axis are from the evening before.
    """
    a = calendar_inputs()
    rows = np.flatnonzero(a["group"] == 0)  # bank holidays
    assert len(rows) == 210 and (a["n"][rows] == 48).all()
    steps = a["first"][rows, None] + np.arange(48)
    reading = a["y"][steps, a["j"][rows, None]].astype(float)
    scale = np.nanmean(reading, axis=1, keepdims=True)
    seen = np.isfinite(reading)
    series = {"reading": reading}
    for variant in ("uni", "flag"):
        q = calendar_forecasts(variant, len(a["j"]))[rows, :48, MEDIAN]
        assert np.isfinite(q).all()
        series[variant] = np.where(seen, q, np.nan)
    long = pd.DataFrame({k: (100 * v / scale).ravel() for k, v in series.items()})
    long["slot"] = a["slot"][steps].ravel()
    profile = long.groupby("slot").mean()
    profile["site_days"] = long.groupby("slot").reading.count()
    profile = profile.reset_index()
    profile.insert(1, "local_hour", profile.slot / 2)
    summer = int((a["slot"][a["first"][rows]] != 0).sum())
    info = dict(
        site_days=len(rows),
        days=len(set(a["day"][rows].astype(str))),
        sites=len(set(a["j"][rows])),
        summer_time_site_days=summer,
        missing_readings=int((~seen).sum()),
    )
    return profile, info
