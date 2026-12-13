"""Figure 5g: change in site-scaled CRPS when the readings of nearby sites are added.

All 239,703 test readings, 77 sites, 69 dates, five leads. Both forecasts shift the Chronos-2
quantiles by a ridge correction in six-hour bands; one reads the site's own recent departures from
its usual week, the other also the kriged departures of its nearest sites (Matern-3/2 over
distance; 8 sites and 60 km at 1 to 3 days, 12 sites and 180 km at 7 and 14 days, chosen on
earlier dates). Plotted: with nearby sites minus own site only. 95% intervals: 999 draws of 14-day
date blocks. Below zero is better. The marker is that of Chronos-2 in the paper.
"""

import _fig5 as F
import _paper as P
import pandas as pd

SOURCE = P.ROOT / "results/papers/hospital_forecasting/revision/spatial_forecast_changes.csv"


def main():
    changes = pd.read_csv(SOURCE)
    changes = (
        changes[
            (changes.model == "gp_matched_shrink")
            & (changes.reference == "own")
            & (changes.metric == "site_ncrps")
        ]
        .set_index("lead")
        .loc[P.LEADS]
    )
    assert changes.dates.eq(69).all()
    _, color, marker, filled = F.VARIANTS["chronos2"]
    fig, ax = P.st.figure(P.st.SINGLE_COLUMN)
    P.st.reference_line(ax, 0)
    ax.vlines(
        changes.index,
        changes.lo,
        changes.hi,
        color=color,
        linewidth=P.st.LINEWIDTH["secondary"],
        zorder=2,
    )
    ax.plot(changes.index, changes.change, zorder=3, **F.marker_style(color, marker, filled))
    ax.set(
        xlim=(0.3, 14.7),
        xticks=P.LEADS,
        ylim=(-0.04, 0.06),
        yticks=[-0.04, -0.02, 0, 0.02, 0.04, 0.06],
        xlabel="Lead time (days)",
        ylabel="Change in site-scaled CRPS with\nnearby meters (percentage points)",
    )
    P.st.style_axis(ax, grid="y")
    fig.subplots_adjust(left=0.2, right=0.975, top=0.975, bottom=0.27)
    F.full_canvas(fig)
    data = changes.reset_index()[
        ["lead", "change", "lo", "hi", "blocks", "bootstrap_draws", "dates"]
    ]
    data = data.rename(columns={"lead": "lead_days", "change": "crps_change_points"})
    P.save(fig, "fig5g_nearby_meters", data=data)


if __name__ == "__main__":
    main()
