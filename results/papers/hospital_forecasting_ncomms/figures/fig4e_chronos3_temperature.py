"""Figure 4e: daily error of Chronos-3 Large against the change in temperature, one day ahead.

Chronos-3 Large reads the meter history only. For each of the 5,032 site-days of the main test
(77 sites, 69 dates): daily error = import of the day over the sum of the forecast medians, minus
one, in % (above zero the forecast was too low; the log ratio is limited to +-0.5 before, which
touches 1% of site-days). Temperature change: the ERA5 daily mean of the target day minus the mean
of the seven days before the issue day (observed, not a forecast). Site-days are binned by the
change (limits at -6, -4, ..., 6 C, the outer bins open) and each bin is drawn at the mean change
of its site-days.

95% intervals: 999 draws of 14-day date blocks. The coldest bin (58 site-days) lies on a single
test date, so it has no interval and is drawn with an open marker (the only open marker of this
panel; it does not mark a sample as in panel a).
"""

import _fig4 as F
import _paper as P
import numpy as np
import pandas as pd

POOLED = P.STUDY / "chronos3_pooled"
EDGES = [-np.inf, -6, -4, -2, 0, 2, 4, 6, np.inf]
NAMES = ["-6 or less", "-6 to -4", "-4 to -2", "-2 to 0", "0 to 2", "2 to 4", "4 to 6", "6 or more"]


def main():
    binned = pd.read_csv(POOLED / "figure_binned_lead1.csv").set_index("bin")
    cells = pd.read_parquet(POOLED / "cells.parquet")
    cells = cells[cells.lead == 1].assign(error=lambda c: 100 * (np.exp(c.r) - 1))
    cells["bin"] = pd.cut(cells.anom, EDGES, labels=False)
    cells["block"] = (cells.date - cells.date.min()).dt.days // 14
    by_bin = cells.groupby("bin")
    # The archived estimates must be those of the archived site-days.
    assert (
        np.allclose(by_bin.error.mean(), binned["mean"]) and (by_bin.size() == binned.cells).all()
    )
    data = pd.DataFrame(
        dict(
            temperature_change_bin_c=NAMES,
            mean_temperature_change_c=by_bin.anom.mean(),
            daily_error_pct=binned["mean"],
            lo=binned.lo,
            hi=binned.hi,
            site_days=binned.cells,
            sites=by_bin.site.nunique(),
            dates=by_bin.date.nunique(),
            date_blocks=by_bin.block.nunique(),
        )
    )
    single = data.date_blocks == 1
    data.loc[single, ["lo", "hi"]] = np.nan  # one block: no interval
    color, marker = F.FOUNDATION, F.LARGE[2]
    fig, ax = P.st.figure(P.st.SINGLE_COLUMN)
    P.st.reference_line(ax, 0)
    for r in data.itertuples(index=False):
        if np.isfinite(r.lo):
            F.interval(
                ax, r.mean_temperature_change_c, r.daily_error_pct, r.lo, r.hi, color, marker
            )
        else:
            ax.plot(
                [r.mean_temperature_change_c],
                [r.daily_error_pct],
                zorder=3,
                **F.marker_style(color, marker, filled=False),
            )
    ax.set(
        xlim=(-9, 9),
        xticks=range(-8, 9, 2),
        ylim=(-6, 12),
        yticks=range(-6, 13, 3),
        xlabel="Temperature against the week before issue (°C)",
        ylabel=f"Daily error of {F.LARGE[0]} (%)",
    )
    P.st.style_axis(ax, grid="y")
    fig.subplots_adjust(left=0.14, right=0.985, top=0.985, bottom=0.34)
    F.full_width(fig)
    P.save(fig, "fig4e_chronos3_temperature", data=data.round(3))


if __name__ == "__main__":
    main()
