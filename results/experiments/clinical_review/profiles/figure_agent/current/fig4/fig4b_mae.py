"""Fig. 4b: mean absolute error of the median forecast on each of the seven days after issue.

Source ``fig4abc_scores.csv`` (``mae_pct``, rows ``day_1``-``day_7``), % of each site's mean grid
demand during estimation, site means weighted equally. Same methods, strokes and markers as a; no
intervals (the CRPS confidence limits belong to a alone).
"""

from _fig4 import (
    DAY_LABEL,
    MEAN_DEMAND,
    METHODS,
    N,
    by_day,
    cadence,
    method_line,
    pd,
    row_panel,
    scores,
)

NAME = "fig4b_mae"
YLIM = (10.0, 20.5)


def main():
    s = scores(cadence())
    fig, ax = row_panel()
    N.style_axis(ax, grid="y")
    rows = []
    for key, *_ in METHODS:
        d = by_day(s, key)
        method_line(ax, d.day, d.mae_pct, key, zorder=3)
        rows.append(d[["method", "lead_window", "mae_pct"]])
    data = pd.concat(rows)
    assert YLIM[0] < data.mae_pct.min() and data.mae_pct.max() < YLIM[1]
    ax.set_xlim(0.6, 7.4)
    ax.set_xticks(range(1, 8))
    ax.set_ylim(*YLIM)
    ax.set_yticks([10, 12, 14, 16, 18, 20])
    ax.set_xlabel(DAY_LABEL)
    ax.set_ylabel(f"MAE ({MEAN_DEMAND})")
    N.save(fig, NAME, data=data.round(4))


if __name__ == "__main__":
    main()
