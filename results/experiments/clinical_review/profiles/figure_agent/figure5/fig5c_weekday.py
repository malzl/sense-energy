"""Fig. 5c: site-mean CRPS by day of the week, bank holidays set apart, one facet per service class.

Source: ``profiles/sites/weekday.csv`` (``site_analysis.run``), day-ahead Chronos-3 Large with
calendar and issued temperature (103 levels), 1 June 2025-8 May 2026. For each day type the
site's CRPS averages its observed half-hours on those dates; sites are then weighted equally.
Ordinary weekdays exclude bank holidays; the bank-holiday column pools the seven weekday bank
holidays of the test period (25 Aug, 25 and 26 Dec 2025, 1 Jan, 3 and 6 Apr, 4 May 2026), shared
by all sites (516 site-days). Clock-change days are excluded throughout.

Each facet: one service class. Mark: mean across the class's sites (service colour and shape),
joined Monday to Sunday by a thin line; vertical bar: interquartile range across those sites
(25th to 75th percentile of site means). Reference: the mean across all 77 sites as the draft's
dashed grey reference line, repeated in every facet. Shared linear vertical scale.
"""

import numpy as np
import pandas as pd
from _fig5 import CRPS_LABEL, FULL, MODEL, SERVICE, SITES, F, N, axes_mm, figure

NAME = "fig5c_weekday"
HEIGHT = 47.0
AX_Y, AX_H = 10.5, 29.0
LEFT, RIGHT, GAP = 13.0, 2.5, 5.0
DAYS = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]
BH = "Bank holiday"
X = {**{d: k for k, d in enumerate(DAYS)}, BH: 8.0}
YLIM, YTICKS = (0, 17), [0, 5, 10, 15]
OVERALL = dict(N.REFERENCE_LINE)  # dashed grey: the reference of all 77 sites


def load():
    w = pd.read_csv(SITES / "weekday.csv")
    w = w[(w.model == MODEL) & (w.lead == 1) & w.dimension.isin(["all", "service"])].copy()
    assert set(w.period) == {*DAYS, BH} and len(w) == 8 * 4
    s = w.set_index(["category", "period"])
    assert (
        round(s.loc[("All", "Sun"), "crps"], 2) == 5.41
        and round(s.loc[("All", "Wed"), "crps"], 2) == 9.14
    )
    assert round(s.loc[("All", BH), "crps"], 2) == 7.13 and s.loc[("All", BH), "days"] == 516
    assert (w.groupby("period").sites.max() == 77).all()
    return w


def main():
    w = load()
    overall = w[w.category == "All"].set_index("period")
    fig = figure(FULL, HEIGHT)
    width = (FULL - LEFT - RIGHT - 2 * GAP) / 3
    cv = axes_mm(fig, 0, 0, FULL, HEIGHT)
    cv.set_xlim(0, FULL)
    cv.set_ylim(0, HEIGHT)
    cv.axis("off")
    for k, service in enumerate(["Acute", "Other inpatient", "Other clinical"]):
        group = SERVICE[service]
        colour, marker = N.GROUP3[group], N.GROUP3_MARKER[group]
        x0 = LEFT + k * (width + GAP)
        ax = axes_mm(fig, x0, AX_Y, width, AX_H)
        N.style_axis(ax)
        g = w[w.category == service].set_index("period")
        # Reference: all 77 sites.
        ax.plot([X[d] for d in DAYS], overall.loc[DAYS, "crps"], **OVERALL)
        ax.plot([X[BH] - 0.38, X[BH] + 0.38], [overall.loc[BH, "crps"]] * 2, **OVERALL)
        # Class: interquartile range across sites, mean, and the weekly line.
        for p in [*DAYS, BH]:
            ax.plot([X[p]] * 2, [g.loc[p, "p25"], g.loc[p, "p75"]], color=F.tint(colour, 0.38 if group != "other clinical" else 0.26),
                    lw=2.6, solid_capstyle="butt", zorder=2)  # fmt: skip
        ax.plot(
            [X[d] for d in DAYS], g.loc[DAYS, "crps"], color=colour, lw=N.LW["reference"], zorder=3
        )
        ax.plot([X[p] for p in [*DAYS, BH]], g.loc[[*DAYS, BH], "crps"], ls="none", marker=marker,
                ms=F.marker_size(marker), mfc=colour, mec="white", mew=N.LINE_MARKER_EDGE, zorder=4)  # fmt: skip
        ax.set_xlim(-0.7, 8.7)
        ax.set_ylim(*YLIM)
        ax.set_yticks(YTICKS)
        ax.set_xticks([X[p] for p in [*DAYS, BH]])
        ax.set_xticklabels([*DAYS, "Bank\nholidays"], linespacing=0.95)
        ax.tick_params(axis="x", length=0, pad=2.5)
        if k == 0:
            ax.set_ylabel(CRPS_LABEL)
        else:
            ax.tick_params(axis="y", labelleft=False)
        # Facet name with its service symbol (the class key of this panel).
        yy = AX_Y + AX_H + 3.4
        cv.plot(x0 + 1.2, yy, ls="none", marker=marker, ms=F.marker_size(marker), mfc=colour, mec="white",
                mew=N.LINE_MARKER_EDGE)  # fmt: skip
        F.text(cv, x0 + 2.8, yy, service, size=F.LABEL, va="center")
    # Key for the reference line, flush right on the facet-name row.
    yy = AX_Y + AX_H + 3.4
    xr = FULL - RIGHT
    F.text(cv, xr, yy, "all sites", va="center", ha="right")
    cv.plot([xr - 15.5, xr - 10.0], [yy, yy], **OVERALL)

    out = w[
        ["category", "period", "sites", "trusts", "days", "crps", "median_crps", "p25", "p75"]
    ].copy()
    out = out.rename(
        columns={"category": "service", "period": "day_type", "crps": "mean_crps_pct_of_mean"}
    )
    out["day_type"] = pd.Categorical(out.day_type, [*DAYS, BH], ordered=True)
    out = out.sort_values(["service", "day_type"]).round(3)
    assert np.isfinite(out[["mean_crps_pct_of_mean", "p25", "p75"]]).all().all()
    N.save(fig, NAME, data=out)


if __name__ == "__main__":
    main()
