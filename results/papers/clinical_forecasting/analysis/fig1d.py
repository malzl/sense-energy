"""Relative profiles for ordinary weekdays, weekends and bank holidays."""

import numpy as np
import pandas as pd
from common_paper import F, P, save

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
                x,
                mid,
                color=colour,
                lw=P.st.LINEWIDTH["secondary"],
                label=None if k else ("inpatient" if group == "inpatient" else "other clinical"),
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
    ax.set_xlabel("Time of day, 00:00 to 24:00 local time")
    P.st.add_bottom_legend(ax, anchor_y=-0.32, bottom=0.33)
    fig.subplots_adjust(left=0.15, right=0.97, top=0.97)
    data = pd.concat(rows, ignore_index=True).round(3)
    save(fig, "fig1c_day_profiles", data=data)
    summary = data.groupby(["group", "day_kind"]).median_pct.agg(["min", "max", "mean"])
    print(summary.round(1).to_string())


if __name__ == "__main__":
    main()
