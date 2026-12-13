"""Figure 6d: how fast the forecasts absorb a level shift in a site's import.

Level shifts: breaks of at least 5% in the weather- and calendar-adjusted daily import of a site
(PELT, segments of at least 28 days), with at least 28 days of scored forecasts on both sides
inside the test year: 105 breaks at 54 sites in 16 trusts (60 persistent shifts, 19 excursions
that are taken back within 91 days and the 26 returns that end them). For each scored day after
a break: the forecast error in the direction of the break (reading minus median forecast, % of
the day's import), minus its mean over the eight weeks before, divided by the size of the break:
the share of the shift not yet in the forecast (100% = forecast still at the old level, 0% =
absorbed). Points: mean over breaks in bins of days since the break; bars: 95% intervals from
3,999 draws of whole trusts.

Frozen results: ``drivers/estate/h4_bins.csv`` (set "test year": Chronos-3 Large and LightGBM
with meter and calendar inputs one day ahead, the same 5,032 site-days) and
``drivers/estate/h4_leads_bins.csv`` (Chronos-3 Large seven days ahead, on the 4,824 site-days
scored at every lead).
"""

import _paper as P
import numpy as np
import pandas as pd

RESULTS = P.DRIVERS / "estate"
BINS = [(0, 7), (8, 14), (15, 28), (29, 56)]
LARGE, TREE = P.MODELS["large_c32768"], P.MODELS["lgb_q_calendar"]
# source file, model key, set, legend entry, model, filled marker, line style, offset
SERIES = [
    ("h4_bins.csv", "Large", "test year", f"{LARGE[0]}, 1 day ahead", LARGE, True, "-", -0.14),
    ("h4_leads_bins.csv", "Large_d07", None, f"{LARGE[0]}, 7 days ahead", LARGE, False, "--", 0.0),
    ("h4_bins.csv", "Tree", "test year", f"{TREE[0]}, 1 day ahead", TREE, True, "-", 0.14),
]


def main():
    fig, ax = P.st.figure()
    fig.subplots_adjust(top=0.97)
    P.st.style_axis(ax, grid="y")
    P.st.reference_line(ax, 0)
    rows = []
    for source, key, subset, label, (_, role, marker), filled, line, shift in SERIES:
        table = pd.read_csv(RESULTS / source)
        if subset is not None:
            table = table[table.set.eq(subset)]
        part = table[table.model.eq(key)].set_index(["from_day", "to_day"]).loc[BINS].reset_index()
        colour = P.ROLE_COLORS[role]
        mean, lo, hi = (100 * part[c] for c in ("unabsorbed", "unabsorbed_lo", "unabsorbed_hi"))
        ax.errorbar(
            np.arange(len(BINS)) + shift,
            mean,
            yerr=[mean - lo, hi - mean],
            marker=marker,
            color=colour,
            mfc=colour if filled else "white",
            mec=colour,
            ms=P.st.MARKER_SIZE,
            mew=0.8,
            lw=P.st.LINEWIDTH["secondary"],
            ls=line,
            elinewidth=P.st.LINEWIDTH["secondary"],
            label=label,
        )
        rows.append(
            pd.DataFrame(
                {
                    "series": label,
                    "from_day": part.from_day,
                    "to_day": part.to_day,
                    "breaks": part.breaks,
                    "trusts": part.trusts,
                    "not_absorbed_pct": mean,
                    "lower_pct": lo,
                    "upper_pct": hi,
                }
            )
        )
    ax.set_xticks(range(len(BINS)), [f"{a} to {b}" for a, b in BINS])
    ax.set_xlim(-0.5, len(BINS) - 0.5)
    ax.set_xlabel("Days since the level shift")
    ax.set_ylabel("Shift not yet in the forecast\n(% of the shift)")
    P.st.add_bottom_legend(ax, lowercase=False, ncol=1, anchor_y=-0.25, bottom=0.42)
    P.save(fig, "fig6d_level_shift_recovery", data=pd.concat(rows, ignore_index=True).round(1))


if __name__ == "__main__":
    main()
