"""Fig. 4c: coverage against width of the central 80% interval over the whole week.

Source ``fig4abc_scores.csv`` rows ``week`` (all 336 half-hours after issue): ``width80_pct``
(mean width, % of each site's mean grid demand during estimation) horizontally and
``coverage80_pct`` (% of observations inside) vertically, site means weighted equally; dashed
reference at the nominal 80%. One mark per method (markers of a); no fitted line.
"""

from _fig4 import METHODS, N, cadence, method_marker, row_panel, scores

NAME = "fig4c_coverage"
XLIM, YLIM = (42.0, 58.0), (70.0, 86.0)


def main():
    s = scores(cadence())
    w = s[s.lead_window == "week"].set_index("method")
    fig, ax = row_panel()
    N.reference(ax, y=80.0)
    for key, *_ in METHODS:
        method_marker(ax, w.width80_pct[key], w.coverage80_pct[key], key, scale=1.25, zorder=3)
    assert XLIM[0] < w.width80_pct.min() and w.width80_pct.max() < XLIM[1]
    assert YLIM[0] < w.coverage80_pct.min() and w.coverage80_pct.max() < YLIM[1]
    ax.set_xlim(*XLIM)
    ax.set_ylim(*YLIM)
    ax.set_xticks([45, 50, 55])
    ax.set_yticks([70, 75, 80, 85])
    ax.set_xlabel("Width (% of mean demand)")
    ax.set_ylabel("Coverage (%)")
    N.save(fig, NAME, data=w.reset_index()[["method", "width80_pct", "coverage80_pct"]].round(4))


if __name__ == "__main__":
    main()
