"""Fig. 4e (float fig2_float): quantile reliability one day ahead.

For each of the 13 quantile levels (5 to 95 %), the share of the 1,199,016 scored half-hours at or
below the forecast quantile minus the level, in percentage points (positive: the quantile lies too
high), pooled over half-hours, for the three comparators of b and Chronos-3 Large. Models are told
apart by colour and line style (``N.MODEL_STYLE``; all four are solid) without marker shapes, which
belong to the site groups; Chronos-3 Large is drawn heavier. Key: the fill-and-line handles under b
and Chronos-3 Large's line under c. Dashed grey line: nominal (zero deviation).

Frozen data: ``advance_information_ncomms/figures/fig2e_reliability_data.csv`` (v2 shares, which do
not depend on the score; the draft kept the v2 panel unchanged). Its block-bootstrap intervals
(``dev_lo``, ``dev_hi``) are copied to the data file but not drawn, as in the v2 panel: four
overlapping bands hid the curves.

Exception to the specification (as in v2): calibration is drawn as the deviation from nominal, not
observed against nominal, because every curve lies within 4 points of the diagonal.
"""

import _benchmark as B
import numpy as np
import pandas as pd
from _benchmark import N

NAME = "fig2e_reliability"
LEVELS = (5, 25, 50, 75, 95)
MODELS = B.COMPARATORS_B + [B.REFERENCE]  # fixed order simple to complex


def main():
    r = pd.read_csv(B.RELIABILITY)
    r = r[r.model.isin(MODELS)].copy()
    assert r.slots.eq(1_199_016).all() and r.groupby("model").size().eq(13).all()
    r["name"] = r.model.map(B.NAME)

    fig, ax = N.panel("half", B.ROW["de"], legend_rows=B.LEGEND_ROWS["de"])
    N.style_axis(ax)
    N.reference(ax, y=0.0)
    for key in MODELS:
        part = r[r.model.eq(key)].sort_values("level")
        ax.plot(part.nominal_pct, part.deviation, solid_capstyle="round", **B.model_line(key))
    ax.set_xlim(0, 100)
    ax.set_xticks(LEVELS)
    ax.set_ylim(-4.5, 4.5)
    ax.set_yticks(np.arange(-4, 5, 2))
    assert r.deviation.abs().max() < 4.5
    ax.set_xlabel(N.LABELS["quantile_level"])
    ax.set_ylabel(B.two_lines(N.LABELS["quantile_excess"]))
    cols = [
        "model",
        "name",
        "level",
        "nominal_pct",
        "share_pct",
        "deviation",
        "dev_lo",
        "dev_hi",
        "slots",
    ]
    N.save(fig, NAME, data=r[cols])


if __name__ == "__main__":
    main()
