"""Fig. 2c (old 2d): how the working week changes grid demand, one strip per service group.

Data: per-site profiles recomputed by the original helper ``_descriptive.site_day_profiles``
(which asserts every frozen aggregate of the old panel): for each site and day type, mean grid
demand in each local half-hour, % of the site's mean on ordinary weekdays. June 2023 to May 2025,
clock changes left out: 506 ordinary weekdays, 105 Saturdays, 100 Sundays and 16 weekday bank
holidays (asserted). Line: median across sites; band: interquartile range across sites (not a
forecast interval); dashed line: 100 %. One common vertical scale; each block runs from local
midnight to midnight, in the order ordinary weekdays, Saturdays, Sundays, weekday bank holidays.

Each strip is named in words above it, in ink, after the group symbol (colour and shape of a and
d). Two widths: ``fig2c_profiles_half`` (81 mm, the original position beside d) and
``fig2c_profiles_full`` (168 mm, for the layout with e).
"""

import numpy as np
import pandas as pd
from _fig2 import GROUP_NAME, LABEL, LABELS, ROW_BOTTOM, TEXT, D, N, group_mark

KINDS = ["weekday", "Saturday", "Sunday", "bank holiday"]
BLOCK_NAMES = {
    "half": ["weekday", "Saturday", "Sunday", "bank holiday"],
    "full": ["Ordinary weekdays", "Saturdays", "Sundays", "Weekday bank holidays"],
}
GAP = 0.14  # space between blocks (days)
SLOTS = 48
YLIM = (40.0, 170.0)
STRIP_GAP = 4.2  # mm between strips: room for the strip names
HEIGHT = {"half": ROW_BOTTOM, "full": 52.0}
LEGEND_ROWS = {"half": 2, "full": 0}  # half: same bottom margin as d (two legend rows)


def block_x(k, slot):
    return k * (1.0 + GAP) + (np.asarray(slot) + 0.5) / SLOTS


def draw(width, profiles, sites, counts):
    fig, frame = N.panel(width, HEIGHT[width], top=4.0, legend_rows=LEGEND_ROWS[width])
    axes = D.strips(fig, frame, gap_mm=STRIP_GAP)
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
                        "median_pct": mid,
                        "p25_pct": low,
                        "p75_pct": high,
                    }
                )
            )
        last = group == N.GROUP3_ORDER[-1]
        ax.set_xticks(edges + 0.5, BLOCK_NAMES[width] if last else [])
        ax.set_xticks(np.concatenate([edges, edges + 1.0]), minor=True)
        ax.tick_params(axis="x", which="major", length=0)
        ax.tick_params(axis="x", which="minor", length=N.TICK_LENGTH, width=N.LW["tick"])
        ax.set_xlim(-0.03, edges[-1] + 1.03)
        ax.set_ylim(*YLIM)
        ax.set_yticks([50, 100, 150])
        # Strip name: group symbol, then the name in ink, just above the strip.
        h_mm = ax.get_position().height * fig._nature_size[1]
        w_mm = ax.get_position().width * fig._nature_size[0]
        y = 1 + 1.7 / h_mm
        group_mark(ax, 0.9 / w_mm, y, group, ax.transAxes)
        ax.text(
            2.3 / w_mm,
            y,
            f"{GROUP_NAME[group]} ({int(member.sum())})",
            transform=ax.transAxes,
            ha="left",
            va="center",
            fontsize=TEXT,
        )
    axes[-1].set_xlabel(LABELS["day_blocks"], fontsize=LABEL)
    axes[1].set_ylabel(LABELS["pct"], fontsize=LABEL)
    N.save(fig, f"fig2c_profiles_{width}", pd.concat(rows, ignore_index=True).round(3))


def main():
    profiles, sites, counts = D.site_day_profiles()
    assert counts == {"weekday": 506, "Saturday": 105, "Sunday": 100, "bank holiday": 16}
    for width in ("half", "full"):
        draw(width, profiles, sites, counts)


if __name__ == "__main__":
    main()
