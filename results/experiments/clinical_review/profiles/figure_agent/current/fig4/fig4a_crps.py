"""Fig. 4a: mean CRPS on each of the seven days after issue, with 95% confidence intervals.

Source ``data/<cadence>/fig4abc_scores.csv`` (rows ``day_1``-``day_7``: ``crps_pct``, ``lo95``,
``hi95``). CRPS of the 103-level forecast in % of each site's mean grid demand during estimation,
averaged within site and then over 77 sites with equal weight. Intervals: pointwise 95%
confidence intervals from 3,999 draws of common 14-day block weights (score table). Four
meter-only methods in the brief's order; seven points each, joined by fine lines; marks staggered
by method so that intervals do not overlap; direct labels at the right (the key for Fig. 4).
"""

from _fig4 import (
    DAY_LABEL,
    FULL,
    MEAN_DEMAND,
    METHODS,
    N,
    axes_mm,
    by_day,
    cadence,
    figure,
    method_line,
    np,
    pd,
    scores,
)

NAME = "fig4a_crps"
HEIGHT = 58.0
AX = dict(x=13.0, y=10.0, w=FULL - 13.0 - 35.0, h=HEIGHT - 10.0 - 2.0)
OFFSET = dict(zip([m[0] for m in METHODS], (-0.12, -0.04, 0.04, 0.12), strict=True))
YLIM = (7.0, 17.5)


def main():
    cad = cadence()
    s = scores(cad)
    fig = figure(FULL, HEIGHT)
    ax = axes_mm(fig, **AX)
    N.style_axis(ax, grid="y")
    rows = []
    for key, label, colour, *_ in METHODS:
        d = by_day(s, key)
        x = d.day + OFFSET[key]
        ax.vlines(x, d.lo95, d.hi95, color=colour, lw=N.LW["reference"], zorder=2)
        method_line(ax, x, d.crps_pct, key, zorder=3)
        last = d.iloc[-1]
        ax.text(
            7.55,
            last.crps_pct,
            label,
            ha="left",
            va="center",
            fontsize=N.FONT["tick"],
            clip_on=False,
        )
        rows.append(d[["method", "lead_window", "crps_pct", "lo95", "hi95"]])
    assert min(r.lo95.min() for r in rows) > YLIM[0] and max(r.hi95.max() for r in rows) < YLIM[1]
    gaps = np.diff(sorted(r.crps_pct.iloc[-1] for r in rows))
    assert gaps.min() * AX["h"] / (YLIM[1] - YLIM[0]) > 2.6, "direct labels would collide"
    ax.set_xlim(0.6, 7.4)
    ax.set_xticks(range(1, 8))
    ax.set_ylim(*YLIM)
    ax.set_yticks([8, 10, 12, 14, 16])
    ax.set_xlabel(DAY_LABEL)
    ax.set_ylabel(f"CRPS ({MEAN_DEMAND})")
    N.save(fig, NAME, data=pd.concat(rows).round(4))


if __name__ == "__main__":
    main()
