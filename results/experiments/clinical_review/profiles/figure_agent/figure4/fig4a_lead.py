"""Fig. 4a: mean CRPS on the first, second and seventh target day after issue, four forecasts.

Equal-site mean of site-normalised CRPS (percent of each site's mean half-hourly grid demand during
estimation) for the weighted mean over eight weeks, kernel density with holidays as Sundays,
LightGBM refitted every 28 days (52 weeks of predictors and calendar) and Chronos-3 Large with
meter readings alone (32,768 half-hours), with pointwise 95 % intervals (3,999 resamples of common
14-day blocks, ``_fig4``). Archived leads only: isolated marks at days 1, 2 and 7, no line through
days 3-6 (not scored), day 14 left to the supplement. Models are offset slightly within a day so
their intervals stay apart, in the order simple to complex; names stand to the right of day 7.
Colour by role (``_nature.ROLE``); the direct label and the fixed order are the second cue.
"""

import _fig4 as F4
import numpy as np
import pandas as pd
from _fig4 import N

NAME = "fig4a_lead"
OFFSET = dict(zip(F4.A_MODELS, (-0.18, -0.06, 0.06, 0.18), strict=True))  # days
YLIM = (7.5, 15.5)
RIGHT = 52.0  # mm for the direct labels
LABEL_GAP = 2.9  # minimum vertical distance between direct labels (mm)


def spread(y_mm: np.ndarray, gap: float) -> np.ndarray:
    """Move label positions apart (keeping their order) until neighbours are ``gap`` apart."""
    order = np.argsort(y_mm)
    y = y_mm[order].astype(float)
    for _ in range(50):
        for i in range(1, len(y)):
            if y[i] - y[i - 1] < gap:
                mid = (y[i] + y[i - 1]) / 2
                y[i - 1], y[i] = mid - gap / 2, mid + gap / 2
    out = np.empty_like(y)
    out[order] = y
    return out


def main():
    rows = []
    for key in F4.A_MODELS:
        for lead in F4.DRAWN_LEADS:
            m = F4.mean_ci(lead, key)
            slots = int(F4.sums(lead).query("model == @key and statistic == 'crps'").slots.iloc[0])
            rows.append(dict(m, name=F4.NAME[key], x_drawn=lead + OFFSET[key], slots=slots))
    d = pd.DataFrame(rows)
    assert d.draws.eq(F4.DRAWS).all() and d.sites.eq(77).all()
    assert d.lo.min() > YLIM[0] and d.hi.max() < YLIM[1]

    fig, ax = N.panel("full", F4.A_HEIGHT, right=RIGHT)
    N.style_axis(ax, grid="y")
    for key in F4.A_MODELS:
        part = d[d.model.eq(key)]
        colour = F4.COLOUR[key]
        for r in part.itertuples():
            ax.plot(
                [r.x_drawn] * 2,
                [r.lo, r.hi],
                color=colour,
                lw=N.LW["secondary"],
                solid_capstyle="butt",
                zorder=3,
            )
        ax.plot(
            part.x_drawn, part["mean"], ls="none", marker="D", ms=N.MEAN_MARKER["markersize"], mfc=colour,
            mec="none", zorder=4,
        )  # fmt: skip
    ax.set_xlim(0.5, 7.5)
    ax.set_xticks(range(1, 8))
    ax.set_ylim(*YLIM)
    ax.set_yticks([8, 10, 12, 14])
    ax.set_xlabel("Target day after issue")
    ax.set_ylabel(F4.LABELS["crps"])

    # Direct labels at the day-7 means, spread to a legible distance in print millimetres.
    w, h = fig._nature_size
    m = fig._nature_margins
    axis_h = h - m["bottom"] - m["top"]
    last = d[d.lead.eq(7)].set_index("model").loc[F4.A_MODELS]
    y_mm = m["bottom"] + (last["mean"].to_numpy() - YLIM[0]) / (YLIM[1] - YLIM[0]) * axis_h
    y_mm = spread(y_mm, LABEL_GAP)
    x_mm = w - RIGHT + 2.0
    for key, yy in zip(F4.A_MODELS, y_mm, strict=True):
        t = fig.text(
            x_mm / w, yy / h, F4.NAME[key], ha="left", va="center", fontsize=N.FONT["legend"]
        )
        F4.fits(fig, t)
    F4.save(
        fig,
        NAME,
        d[
            [
                "model",
                "name",
                "lead",
                "mean",
                "lo",
                "hi",
                "draws",
                "blocks",
                "sites",
                "slots",
                "x_drawn",
            ]
        ],
    )
    print(last[["mean", "lo", "hi"]].round(2))


if __name__ == "__main__":
    main()
