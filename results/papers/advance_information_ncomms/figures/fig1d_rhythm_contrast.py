"""Figure 1d: the weekday-weekend daytime contrast against the night floor (v2 panel).

One point for each of the 77 sites, two pre-test years (1 June 2023 to 31 May 2025), local time;
definitions in ``_fig1``:
x: night floor, the weekday profile's mean over 00:00 to 05:00 in % of the weekday mean;
y: weekend daytime reduction, 100 x (1 - weekend / weekday mean import over 08:00 to 18:00),
   bank holidays excluded.
Colour: sites with inpatient beds (vermillion) and non-inpatient sites (black), as in panels b
and c. Open points:
on-site combined heat and power (grid import there is demand minus own generation).

All sites are inside the plotted range (no exclusion); one mental health site with on-site CHP
has a night floor of about 180%, which sets the right end of the x axis. The reduction is a
difference, so its axis is not forced to start at zero; the dashed line marks no reduction. The
Spearman rank correlation of the two quantities over the 77 sites is written to the data file
(columns spearman_rho and spearman_p, repeated on every row) and to ``fig1_numbers.json``.
"""

import _fig1 as F
import _paper as P
from matplotlib.lines import Line2D
from scipy.stats import spearmanr


def main():
    kwh, days, sites = F.load()
    data = F.rhythm(kwh, days, sites).join(sites[["use", "group", "chp"]]).reset_index()
    rho = spearmanr(data.night_floor_pct, data.weekend_reduction_pct)
    data["spearman_rho"] = rho.statistic
    data["spearman_p"] = rho.pvalue

    fig, ax = P.st.figure(P.st.SINGLE_COLUMN)
    size = P.st.MARKER_SIZE
    for (group, chp), part in data.groupby(["group", "chp"]):
        colour = P.GROUP_COLORS[group]
        ax.scatter(
            part.night_floor_pct,
            part.weekend_reduction_pct,
            s=size**2,
            facecolor="white" if chp else colour,
            edgecolor=colour if chp else "white",
            linewidth=1.0 if chp else 0.4,
            zorder=4 if chp else 3,
        )
    handles = [
        Line2D([], [], ls="none", marker="o", ms=size, mfc=P.GROUP_COLORS[g], mec="white")
        for g in P.GROUP_ORDER
    ]
    grey = P.st.COLORS["grey"]
    handles.append(Line2D([], [], ls="none", marker="o", ms=size, mfc="white", mec=grey, mew=1.0))
    P.st.reference_line(ax, 0.0)  # no weekend reduction
    ax.set_xlim(20, 190)
    ax.set_ylim(-5, 90)
    ax.set_xticks(range(30, 181, 30))
    ax.set_yticks(range(0, 91, 15))
    ax.set_xlabel("Night floor (% of weekday mean)")
    ax.set_ylabel("Weekend daytime reduction\n(% of weekday daytime import)")
    P.st.add_bottom_legend(
        ax, handles=handles, labels=[*P.GROUP_ORDER, P.st.CHP_NAMES[True]], bottom=0.30
    )
    fig.subplots_adjust(left=0.17, right=0.97, top=0.97)
    F.pin_width(fig)
    P.save(fig, "fig1d_rhythm_contrast", data=data.round(4))
    print(f"Spearman rho {rho.statistic:.3f}, p {rho.pvalue:.2g}, n {len(data)}")
    print(data.groupby("group")[["night_floor_pct", "weekend_reduction_pct"]].median().round(1))


if __name__ == "__main__":
    main()
