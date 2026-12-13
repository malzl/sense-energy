"""Figure 5h: scaled CRPS of the direct Chronos-3 Large forecast at each level of the hierarchy.

79 meters, 71 sites and 12 trusts (433 trust-days on 69 test dates; each trust-day has all its
meters complete), and the total of the trusts complete on each date (69 days, 2 to 11 trusts; not
the NHS total). Meters, sites and trusts: summed CRPS over summed import for each node, mean over
nodes. Total: CRPS over the import of the day, mean over days (dashed, because the scaling
differs). The intervals of the levels are in the data file; they overlap and are not drawn.

Exception to the role colours, recorded here: the four levels are one model, so colour cannot
follow the role. The levels are ordered, so they take four steps of the sequential map of the
specification (viridis, without its yellow end).
"""

import _fig5 as F
import _paper as P
import matplotlib as mpl
import pandas as pd

HIERARCHY = P.STUDY / "chronos3/large/hierarchy"
# level -> (legend entry, marker, line style)
LEVELS = {
    "meter": ("meters", "o", "-"),
    "site": ("sites", "s", "-"),
    "trust": ("trusts", "^", "-"),
    "total": ("total of the trusts", "D", (0, (3, 1.5))),
}


def main():
    scores = pd.read_csv(HIERARCHY / "native/scores.csv")
    scores = scores[scores.method == "direct"].set_index(["level", "lead"])
    total = pd.read_csv(HIERARCHY / "probabilistic/national/point_scores.csv")
    total = total[(total.method == "direct") & (total.metric == "ncrps")].set_index("lead")
    assert total.dates.eq(69).all()
    tones = mpl.colormaps["viridis"]([0.0, 0.25, 0.5, 0.75])
    fig, ax = P.st.figure(P.st.SINGLE_COLUMN)
    records = []
    for (level, (label, marker, dash)), tone in zip(LEVELS.items(), tones, strict=True):
        if level == "total":
            part = total.loc[P.LEADS].rename(
                columns={"change": "ncrps", "lo": "ncrps_lo", "hi": "ncrps_hi"}
            )
            nodes, days = 1, 69
        else:
            part = scores.loc[level].loc[P.LEADS]
            nodes, days = int(part.nodes.iloc[0]), int(part.node_days.iloc[0])
        ax.plot(
            P.LEADS,
            part.ncrps,
            color=tone,
            marker=marker,
            linestyle=dash,
            linewidth=P.st.LINEWIDTH["primary"],
            markersize=P.st.MARKER_SIZE,
            markeredgewidth=P.st.MARKER_EDGE,
            label=label,
        )
        records.append(
            pd.DataFrame(
                dict(
                    level=level,
                    nodes=nodes,
                    node_days=days,
                    lead_days=P.LEADS,
                    scaled_crps_pct=part.ncrps.to_numpy(),
                    lo=part.ncrps_lo.to_numpy(),
                    hi=part.ncrps_hi.to_numpy(),
                )
            )
        )
    ax.set(
        xlim=(0.3, 14.7),
        xticks=P.LEADS,
        ylim=(0, 15),
        yticks=range(0, 16, 3),
        xlabel="Lead time (days)",
        ylabel="Scaled CRPS (% of demand at the level)",
    )
    P.st.style_axis(ax, grid="y")
    P.st.add_bottom_legend(ax, ncol=4)
    fig.subplots_adjust(left=0.13, right=0.975, top=0.975, bottom=0.27)
    F.full_canvas(fig)
    P.save(fig, "fig5h_levels_leads", data=pd.concat(records, ignore_index=True).round(4))


if __name__ == "__main__":
    main()
