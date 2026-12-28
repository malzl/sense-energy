"""Fig. 2a (lead panel; old 2c): how the day type changes grid demand in each site group.

A grid of small axes: columns are the day types (ordinary weekdays, Saturdays, Sundays, weekday
bank holidays; headings above), rows are the three site groups (group symbol and name above each
row, as in the earlier panel). Each axes runs from 00:00 to 24:00 local time with hour ticks every
six hours (0, 6, 12 and 18 labelled on the bottom row; 24 unlabelled so that it does not run
into the 0 of the next day type).

Data, unchanged from the earlier panel: per-site profiles from ``_descriptive.site_day_profiles``
(asserts the frozen aggregates of the draft). For each site and day type, mean grid demand in each
local half-hour as % of the site's mean on ordinary weekdays; June 2023 to May 2025, clock changes
left out: 506 ordinary weekdays, 105 Saturdays, 100 Sundays, 16 weekday bank holidays. Line:
median across sites; band: interquartile range across sites (not a forecast interval); dashed
line: 100 %. The plotted aggregates are asserted equal to the earlier panel's data file.
"""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from _fig2_shared import A_HEIGHT, FULL, GROUP_NAME, LABEL, LABELS, OLD, TEXT, D, N, old

NAME = "fig2a_profiles"
KINDS = ["weekday", "Saturday", "Sunday", "bank holiday"]
HEADINGS = ["Ordinary weekdays", "Saturdays", "Sundays", "Weekday bank holidays"]
SLOTS = 48
YLIM = (40.0, 170.0)
LEFT, RIGHT, BOTTOM = 13.0, 2.5, 8.5
HEADING = 4.0  # line of the column headings (mm)
NAME_LINE = 5.0  # group name above each row (mm); clears the ticks of the row above
COL_GAP = 4.0  # between day types (mm)


def main():
    profiles, site_groups, counts = D.site_day_profiles()
    assert counts == {"weekday": 506, "Saturday": 105, "Sunday": 100, "bank holiday": 16}
    w, h = FULL, A_HEIGHT
    fig = plt.figure(figsize=(w * N.MM, h * N.MM))
    fig._nature_size = (w, h)
    fig._nature_margins = dict(left=LEFT, right=RIGHT, top=HEADING, bottom=BOTTOM)
    strip = (h - HEADING - BOTTOM - 3 * NAME_LINE) / 3
    col = (w - LEFT - RIGHT - 3 * COL_GAP) / 4
    x = (np.arange(SLOTS) + 0.5) / 2  # hours

    rows = []
    axes = {}
    for r, group in enumerate(N.GROUP3_ORDER):
        bottom = BOTTOM + (2 - r) * (strip + NAME_LINE)
        member = site_groups.group.eq(group).to_numpy()
        colour = N.GROUP3[group]
        for k, kind in enumerate(KINDS):
            left = LEFT + k * (col + COL_GAP)
            ax = fig.add_axes([left / w, bottom / h, col / w, strip / h])
            axes[r, k] = ax
            N.style_axis(ax)
            N.reference(ax, y=100)
            low, mid, high = np.percentile(profiles[kind][:, member], [25, 50, 75], axis=1)
            assert YLIM[0] < low.min() and high.max() < YLIM[1]
            ax.fill_between(x, low, high, color=colour, alpha=N.BAND_ALPHA, lw=0)
            ax.plot(x, mid, color=colour, lw=N.LW["secondary"], zorder=3)
            ax.set_xlim(0, 24)
            ax.set_ylim(*YLIM)
            ax.set_xticks([0, 6, 12, 18, 24], ["0", "6", "12", "18", ""])  # 24 unlabelled
            if r < 2:
                ax.tick_params(axis="x", labelbottom=False)
            if k:
                ax.spines["left"].set_visible(False)
                ax.tick_params(axis="y", left=False, labelleft=False)
            else:
                ax.set_yticks([50, 100, 150])
            rows.append(
                pd.DataFrame(
                    {
                        "group": group,
                        "n_sites": int(member.sum()),
                        "day_kind": kind,
                        "days": counts[kind],
                        "slot": np.arange(SLOTS),
                        "median_pct": mid,
                        "p25_pct": low,
                        "p75_pct": high,
                    }
                )
            )
        # Row name: group symbol, then the name in ink, just above the row.
        y = bottom + strip + 2.1
        old.group_mark(axes[r, 0], (LEFT + 0.9) / w, y / h, group, fig.transFigure)
        fig.text(
            (LEFT + 2.3) / w,
            y / h,
            f"{GROUP_NAME[group]} ({int(member.sum())})",
            ha="left",
            va="center",
            fontsize=TEXT,
        )
    for k, heading in enumerate(HEADINGS):
        centre = LEFT + k * (col + COL_GAP) + col / 2
        fig.text(
            centre / w, (h - HEADING / 2) / h, heading, ha="center", va="center", fontsize=LABEL
        )
    fig.text(
        (LEFT + (w - LEFT - RIGHT) / 2) / w,
        0.8 / h,
        "Hour of day (local time)",
        ha="center",
        va="bottom",
        fontsize=LABEL,
    )
    axes[1, 0].set_ylabel(LABELS["pct"], fontsize=LABEL)

    data = pd.concat(rows, ignore_index=True).round(3)
    earlier = pd.read_csv(OLD / "out/fig2c_profiles_full_data.csv")
    pd.testing.assert_frame_equal(
        data.sort_values(["group", "day_kind", "slot"]).reset_index(drop=True),
        earlier.sort_values(["group", "day_kind", "slot"]).reset_index(drop=True),
        check_exact=False,
        atol=1e-3,
    )
    N.save(fig, NAME, data)


if __name__ == "__main__":
    main()
