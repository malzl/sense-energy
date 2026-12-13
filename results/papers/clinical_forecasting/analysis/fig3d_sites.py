import _paper as P
import numpy as np
import pandas as pd
from common_paper import OUT, save
from matplotlib.lines import Line2D

LEAD = 1


def main():

    d = pd.read_csv(OUT / "analysis/site_pairs.csv")
    d = d[d.lead.eq(LEAD)].sort_values(["change", "site"]).reset_index(drop=True)
    d["rank"] = np.arange(1, len(d) + 1)

    fig, ax = P.st.figure(P.st.SINGLE_COLUMN)
    size = P.st.MARKER_SIZE
    for group in P.GROUP_ORDER:
        part = d[d.group.eq(group)]
        ax.errorbar(
            part["rank"],
            part.change,
            yerr=[part.change - part.lo, part.hi - part.change],
            fmt="o",
            ms=size,
            mfc=P.GROUP_COLORS[group],
            mec="white",
            mew=P.st.MARKER_EDGE,
            ecolor=P.GROUP_COLORS[group],
            elinewidth=P.st.LINEWIDTH["reference"],
            capsize=0,
            zorder=3,
        )
    P.st.reference_line(ax, 0.0)
    ax.set_xlim(0, len(d) + 1)
    ax.set_xticks([1, 20, 40, 60, len(d)])
    ax.set_xlabel("Site, in order of the difference")
    ax.set_ylabel("Chronos-3 Large minus LightGBM,\nCRPS (percentage points)")
    handles = [
        Line2D([], [], ls="none", marker="o", ms=size, mfc=P.GROUP_COLORS[g], mec="white")
        for g in P.GROUP_ORDER
    ]
    P.st.add_bottom_legend(ax, handles=handles, labels=["inpatient", "other clinical"])
    fig.subplots_adjust(left=0.17, right=0.97, top=0.97)
    save(fig, "fig2d_sites", data=d.round(4))
    print(
        f"sites better: {(d.change < 0).sum()} of {len(d)}; interval below zero: "
        f"{(d.hi < 0).sum()}; interval above zero: {(d.lo > 0).sum()}"
    )
    print(d.groupby("group").change.describe().round(2).to_string())


if __name__ == "__main__":
    main()
