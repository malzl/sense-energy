"""Fig. 2d: median half-hourly import profiles by day type, one aligned strip for each site group.

Data: for each site and day type (506 ordinary weekdays, 105 Saturdays, 100 Sundays and 16 weekday
bank holidays from June 2023 to May 2025; clock changes left out), the mean import in each local
half-hour in % of the site's weekday mean. The frozen ``figures/fig1c_day_profiles_data.csv`` of the
draft holds the two-group aggregates (inpatient, other clinical) only, so
``_descriptive.site_day_profiles`` recomputes the per-site profiles with the code path of
``analysis/fig1d.py`` and asserts every frozen median and quartile (inpatient = acute + other
inpatient) before the three groups are formed.

Form (replaces two overlaid groups): three strips, top to bottom acute hospitals (n = 11), other
inpatient sites (n = 26) and other clinical sites (n = 40), in the group colours of panel c (whose
legend names them), stacked like Fig. 3a,b. In each strip, the four day types are four blocks on
one time axis, each from 00:00 to 24:00 local time (minor ticks at the block edges, the day type
named at 12:00); line, the median across sites; shaded band, the interquartile range; dashed
line, 100 % (the weekday mean of each site). All strips share one y scale. The bottom margin
equals panel c's, which holds the legend, so the axes align.
"""

import _descriptive as D
import numpy as np
import pandas as pd
from _descriptive import N

KINDS = ["weekday", "Saturday", "Sunday", "bank holiday"]
GAP = 0.14  # space between the blocks, in days
SLOTS = 48
YLIM = (40.0, 170.0)  # every group median and quartile lies within 47-164 %


def block_x(k: int, slot) -> np.ndarray:
    """x position of half-hour ``slot`` (centre) in block ``k``."""
    return k * (1.0 + GAP) + (np.asarray(slot) + 0.5) / SLOTS


def main():
    profiles, sites, counts = D.site_day_profiles()
    fig, frame = N.panel("half", D.ROW["fig1_bottom"], legend_rows=1)
    axes = D.strips(fig, frame)
    edges = np.array([k * (1.0 + GAP) for k in range(len(KINDS))])
    rows = []
    for ax, group in zip(axes, N.GROUP3_ORDER, strict=True):
        N.style_axis(ax)
        N.reference(ax, y=100)
        colour = N.GROUP3[group]
        member = sites.group.eq(group).to_numpy()
        for k, kind in enumerate(KINDS):
            low, mid, high = np.percentile(profiles[kind][:, member], [25, 50, 75], axis=1)
            assert YLIM[0] < low.min() and high.max() < YLIM[1]
            x = block_x(k, np.arange(SLOTS))
            ax.fill_between(x, low, high, color=colour, alpha=N.BAND_ALPHA, lw=0)
            ax.plot(x, mid, color=colour, lw=N.LW["secondary"], zorder=3)
            rows.append(
                pd.DataFrame(
                    {
                        "group": group,
                        "n_sites": int(member.sum()),
                        "day_kind": kind,
                        "days": counts[kind],
                        "slot": np.arange(SLOTS),
                        "time": pd.date_range("00:00", periods=SLOTS, freq="30min").strftime(
                            "%H:%M"
                        ),
                        "median_pct": mid,
                        "p25_pct": low,
                        "p75_pct": high,
                    }
                )
            )
        ax.set_xticks(edges + 0.5, KINDS if group == N.GROUP3_ORDER[-1] else [])
        ax.set_xticks(np.concatenate([edges, edges + 1.0]), minor=True)
        ax.tick_params(axis="x", which="major", length=0)
        ax.tick_params(axis="x", which="minor", length=N.TICK_LENGTH, width=N.LW["tick"])
        ax.set_xlim(-0.03, edges[-1] + 1.03)
        ax.set_ylim(*YLIM)
        ax.set_yticks([50, 100, 150])
    axes[-1].set_xlabel(N.LABELS["day_blocks"])
    axes[1].set_ylabel(N.LABELS["profile_pct_weekday"])
    data = pd.concat(rows, ignore_index=True)
    print(
        data.groupby(["group", "day_kind"], sort=False)
        .median_pct.agg(["min", "max"])
        .round(1)
        .to_string()
    )
    N.save(fig, "fig1c_day_profiles", data.round(3))


if __name__ == "__main__":
    main()
