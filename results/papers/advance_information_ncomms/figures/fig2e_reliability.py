"""Figure 2e: are the quantiles calibrated? (lead 1)

For each of the 13 quantile levels (0.05 to 0.95): the share of scored test half-hours whose
original reading lies at or below the forecast quantile, minus the level itself, in percentage
points (positive = more outcomes below the quantile than nominal, i.e. the quantile lies too high),
pooled over all scored half-hours of the one-day test cases (1,199,016 half-hours, 77 sites; the
pooling of the scorer's 80% coverage). Models (``_fig2.RELIABILITY``, the four of panel b, same
colours and markers, hence no legend): weekly analogue, kernel density with holiday class, LightGBM
with long-history features, Chronos-3 Large (32,768 half-hours, no covariates). Dashed line:
nominal (zero deviation). 95% percentile intervals of each share from the 14-day block bootstrap of
calendar blocks (3,999 draws, seed 413) are in the data file (``lo``, ``hi``) and their range is
quoted in the caption: drawn as four overlapping bands they hid the curves.

Exception to the specification, recorded here: the specification draws calibration as observed
against nominal with a diagonal and equal limits. Here every curve lies within 4 points of the
diagonal, which on a 0 to 100% square is the width of a line, so the deviation from nominal is
drawn instead (the observed shares themselves are in the data file).

Source: ``fig2_scores/reliability.csv``.
"""

import _fig2 as F
import _paper as P
import numpy as np
from matplotlib.ticker import MultipleLocator


def main():
    F.check_fresh()
    r = F.reliability()
    r = r[r.model.isin(F.RELIABILITY)].copy()
    r["deviation"] = r.share_pct - r.nominal_pct
    r["dev_lo"] = r.lo - r.nominal_pct
    r["dev_hi"] = r.hi - r.nominal_pct
    r["name"] = r.model.map(F.name)

    fig, ax = P.st.figure(P.st.SINGLE_COLUMN)
    for key in F.RELIABILITY:
        part = r[r.model.eq(key)].sort_values("level")
        if part.empty:
            continue
        ax.plot(
            part.nominal_pct,
            part.deviation,
            color=F.color(key),
            lw=P.st.LINEWIDTH["primary" if key == F.REFERENCE else "secondary"],
            marker=F.marker(key),
            ms=P.st.MARKER_SIZE,
            mec="white",
            mew=P.st.MARKER_EDGE,
            zorder=3 if key == F.REFERENCE else 2,
        )
    P.st.reference_line(ax, 0.0)
    ax.set_xlim(0, 100)
    ax.set_xticks([5, 25, 50, 75, 95])
    lim = np.ceil(r.deviation.abs().max() + 0.5)
    ax.set_ylim(-lim, lim)
    ax.yaxis.set_major_locator(MultipleLocator(1 if lim <= 4 else 2))
    ax.set_xlabel("Quantile level (%)")
    ax.set_ylabel("Share of outcomes below the quantile\nminus its level (percentage points)")
    fig.subplots_adjust(left=0.17, right=0.97, top=0.97, bottom=0.30)
    F.pin_width(fig)
    cols = ["model", "name", "level", "nominal_pct", "share_pct", "lo", "hi", "deviation"]
    cols += ["dev_lo", "dev_hi"]
    P.save(fig, "fig2e_reliability", data=r[cols + ["share_equal_site_pct", "slots"]].round(4))
    wide = r.pivot(index="level", columns="model", values="deviation")[F.RELIABILITY]
    print(wide.rename(columns=F.name).round(1).to_string())


if __name__ == "__main__":
    main()
