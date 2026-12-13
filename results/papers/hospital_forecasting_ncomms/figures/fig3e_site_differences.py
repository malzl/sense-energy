"""Figure 3e: Chronos-3 Large minus LightGBM with calendar at each of the 77 sites.

Difference of the site-scaled CRPS (points) of each site, one day ahead (bars) and 14 days ahead
(markers); negative: Chronos-3 Large is better. Sites in the fixed order of the anonymous index
(order of mean import, smallest first). Site values from the archived block sums of the scorecard.
"""

import _fig3 as F
import _paper as P
import pandas as pd

MODEL, REFERENCE = "large_c32768", "lgb_q_calendar"
LEADS = [1, 14]


def main():
    index = F.site_index()
    diff = {k: F.site_scores(MODEL, k) - F.site_scores(REFERENCE, k) for k in LEADS}
    blue, black = P.ROLE_COLORS["foundation"], P.ROLE_COLORS["observed"]
    fig, ax = P.st.figure(P.st.SINGLE_COLUMN)
    P.st.reference_line(ax, 0)
    ax.bar(index, diff[1], width=0.72, color=blue, lw=0, label="one day ahead")
    ax.plot(
        index,
        diff[14],
        ls="none",
        marker="o",
        markersize=2,
        color=black,
        markeredgewidth=0,
        label="14 days ahead",
    )
    ax.set(
        xlim=(0, 78),
        ylim=(-10, 1),
        xlabel="Site (index in order of mean import)",
        ylabel="Chronos-3 Large minus LightGBM,\nsite-scaled CRPS (points)",
    )
    ax.set_xticks([1, 20, 40, 60, 77])
    ax.set_yticks(range(-10, 1, 2), [str(v).replace("-", "−") for v in range(-10, 1, 2)])
    P.st.style_axis(ax, grid="y")
    handles, labels = ax.get_legend_handles_labels()
    P.st.add_bottom_legend(
        ax, handles=handles[::-1], labels=labels[::-1], anchor_y=-0.2, bottom=0.27
    )
    fig.subplots_adjust(left=0.17, right=0.975, top=0.975)
    data = pd.concat(
        [
            pd.DataFrame(
                {
                    "site": index,
                    "lead_days": k,
                    "chronos3_large_site_scaled_crps_pct": F.site_scores(MODEL, k),
                    "lightgbm_calendar_site_scaled_crps_pct": F.site_scores(REFERENCE, k),
                    "difference_points": diff[k],
                }
            )
            for k in LEADS
        ],
        ignore_index=True,
    )
    data["sites_where_chronos3_large_is_better"] = data.groupby(
        "lead_days"
    ).difference_points.transform(lambda d: int((d < 0).sum()))
    P.save(fig, "fig3e_site_differences", data=data.sort_values(["lead_days", "site"]).round(4))


if __name__ == "__main__":
    main()
