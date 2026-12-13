"""Figure 3d: the holiday calendar is worth most at sites whose daytime demand stops at weekends.

One point per site (77): x, the pre-issue weekday-weekend daytime contrast, 100 x (1 - weekend /
weekday mean import over 08:00 to 18:00 in the 12 weeks before each issue, bank holidays
excluded), averaged over the site's holiday cases; y, the site's mean change in site-scaled WIS
on weekday bank holidays from adding the holiday calendar (arm B minus arm A, Chronos-3 Large
with all available history up to 32,768 half-hours; negative = the calendar helps), over its
holiday cases (21 to 29 per site; 2 January 2023 to 4 May 2026). Colours: sites with inpatient
beds (vermillion) and non-inpatient sites (black), as in Figure 1.

Line: the pre-specified linear modifier model fitted by least squares to the 2,140 holiday cases
(``summary.json`` H4, which models the gain A - B = intercept + slope x contrast); drawn here
with the sign of the figure (B - A = -intercept - slope x contrast) over the observed range of
site means. The slope's 95% interval (bootstrap over holiday periods, 3,999 draws), the
leave-one-trust-out comparison with a constant gain and the Spearman correlation of the site
means are repeated on every row of the data file.

Sign convention: the source files and H4 use the gain A - B; this panel shows B - A so that every
change in Figure 3 has the same sign. Source: ``P.ADVANCE/modifier_sites.csv``, ``summary.json``.
"""

import _fig3 as F
import _paper as P
import numpy as np
from matplotlib.lines import Line2D
from scipy.stats import spearmanr


def main():
    h4 = F.summary()["H4"]
    data = F.modifier_sites()
    data["contrast_pct"] = 100.0 * data.contrast
    data["change"] = -data.gain  # B - A, points
    rho = spearmanr(data.contrast_pct, data.change).statistic
    for key in ("slope", "intercept", "slope_lo", "slope_hi", "cases", "sites", "trusts"):
        data[f"h4_{key}"] = h4[key]
    data["h4_loto_mse_modifier"] = h4["lotO_mse_modifier"]
    data["h4_loto_mse_constant"] = h4["lotO_mse_constant"]
    data["h4_trusts_better"] = h4["trusts_better"]
    data["spearman_rho_change"] = rho

    fig, ax = P.st.figure(P.st.SQUARE)
    size = P.st.MARKER_SIZE
    for group in P.GROUP_ORDER:
        part = data[data.group.eq(group)]
        ax.scatter(
            part.contrast_pct,
            part.change,
            s=size**2,
            facecolor=P.GROUP_COLORS[group],
            edgecolor="white",
            linewidth=0.4,
            zorder=3,
        )
    x = np.linspace(data.contrast_pct.min(), data.contrast_pct.max(), 50)
    line = -(h4["intercept"] + h4["slope"] * x / 100.0)
    ax.plot(x, line, color=P.ARM_COLORS["flag"], lw=P.st.LINEWIDTH["primary"], zorder=2)
    P.st.reference_line(ax, 0.0)
    ax.set_xlim(0, 90)
    ax.set_xticks(range(0, 91, 15))
    ax.set_ylim(-40, 5)
    ax.set_yticks(range(-40, 1, 10))
    ax.set_xlabel(
        "Weekday-weekend daytime contrast before\nthe issue (% of weekday daytime import)"
    )
    ax.set_ylabel("Change in WIS with holiday calendar\n(percentage points, site mean)")
    handles = [
        Line2D([], [], ls="none", marker="o", ms=size, mfc=P.GROUP_COLORS[g], mec="white")
        for g in P.GROUP_ORDER
    ]
    handles.append(Line2D([], [], color=P.ARM_COLORS["flag"], lw=P.st.LINEWIDTH["primary"]))
    labels = [*P.GROUP_ORDER, "linear modifier model"]
    P.st.add_bottom_legend(ax, handles=handles, labels=labels, bottom=0.24)
    fig.subplots_adjust(left=0.17, right=0.97, top=0.975)
    F.pin_width(fig)

    cols = ["site", "use", "group", "contrast_pct", "change", "gain"]
    cols += [c for c in data.columns if c.startswith(("h4_", "spearman"))]
    P.save(fig, "fig3d_working_week", data=data[cols].round(4))
    print(f"Spearman (site means, change vs contrast) {rho:.3f}; n {len(data)}")
    print(data.groupby("group")[["contrast_pct", "change"]].median().round(2))


if __name__ == "__main__":
    main()
