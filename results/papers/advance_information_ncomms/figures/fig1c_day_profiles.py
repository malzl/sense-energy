"""Figure 1c: the working week in the daily profile, inpatient against non-inpatient sites (v2).

For each site and each day kind (weekday, Saturday, Sunday, weekday bank holiday; definitions in
``_fig1``) the mean import in each of the 48 local half-hours over the two pre-test years
(1 June 2023 to 31 May 2025; the four clock-change Sundays left out), in % of the site's weekday
mean (the mean of its weekday profile, so each site's weekday profile averages 100%). Lines: the
median over the sites of a group in each half-hour; bands: the 25th to 75th percentile of the
sites. Groups: sites with inpatient beds (vermillion, n = 37) and non-inpatient sites (black,
n = 40), the colours of panels b and d. (Acute against all other sites, the first choice, does not
separate the weekend reduction: see fig1_numbers.json.)

Layout choice (recorded per the specification): the four day kinds are four blocks on one axis,
each running from 00:00 to 24:00 local time (minor ticks at 00:00 and 24:00), named by the
tick labels (major ticks at 12:00), so neither facet titles nor a second legend are needed. The
lines are not joined across blocks.
"""

import _fig1 as F
import _paper as P
import numpy as np
import pandas as pd

GAP = 0.12  # space between the blocks, in days
KIND_LABELS = {
    "weekday": "weekday",
    "Saturday": "Saturday",
    "Sunday": "Sunday",
    "bank holiday": "bank\nholiday",
}


def block_x(k):
    """x positions of the 48 slots of block k (slot centres)."""
    return k * (1.0 + GAP) + (np.arange(P.SLOTS) + 0.5) / P.SLOTS


def main():
    kwh, days, sites = F.load()
    rel = F.relative_profiles(kwh, days)
    rows = []
    fig, ax = P.st.figure(P.st.SINGLE_COLUMN)
    for group in P.GROUP_ORDER:
        member = sites.group.eq(group).to_numpy()
        colour = P.GROUP_COLORS[group]
        for k, kind in enumerate(P.DAY_KINDS):
            values = rel[kind][:, member]
            assert np.isfinite(values).all(), (group, kind)
            low, mid, high = np.percentile(values, [25, 50, 75], axis=1)
            x = block_x(k)
            ax.fill_between(x, low, high, color=colour, alpha=P.st.BAND_ALPHA, linewidth=0)
            ax.plot(
                x, mid, color=colour, lw=P.st.LINEWIDTH["secondary"], label=None if k else group
            )
            rows.append(
                pd.DataFrame(
                    {
                        "group": group,
                        "n_sites": int(member.sum()),
                        "day_kind": kind,
                        "slot": np.arange(P.SLOTS),
                        "time": pd.date_range("00:00", periods=P.SLOTS, freq="30min").strftime(
                            "%H:%M"
                        ),
                        "median_pct": mid,
                        "p25_pct": low,
                        "p75_pct": high,
                    }
                )
            )
    P.st.reference_line(ax, 100.0)
    edges = np.array([k * (1.0 + GAP) for k in range(len(P.DAY_KINDS))])
    ax.set_xticks(edges + 0.5, [KIND_LABELS[k] for k in P.DAY_KINDS])  # 12:00 of each block
    ax.set_xticks(np.concatenate([edges, edges + 1.0]), minor=True)  # 00:00 and 24:00
    ax.tick_params(axis="x", which="minor", length=P.st.TICK_LENGTH, width=P.st.TICK_WIDTH)
    ax.set_xlim(-0.04, edges[-1] + 1.04)
    ax.set_ylim(0, None)
    ax.set_ylabel("Grid import (% of weekday mean)")
    ax.set_xlabel("Day kind, 00:00 to 24:00 local time")
    P.st.add_bottom_legend(ax, anchor_y=-0.32, bottom=0.33)
    fig.subplots_adjust(left=0.15, right=0.97, top=0.97)
    F.pin_width(fig)
    data = pd.concat(rows, ignore_index=True).round(3)
    P.save(fig, "fig1c_day_profiles", data=data)
    summary = data.groupby(["group", "day_kind"]).median_pct.agg(["min", "max", "mean"])
    print(summary.round(1).to_string())


if __name__ == "__main__":
    main()
