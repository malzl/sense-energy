"""Figure 3c: the ladder one day ahead. Site-scaled CRPS of the 13 models over the 77 sites.

For each model, one value for each site: the site's summed CRPS over its summed import on the
scored readings (%), one day ahead, from the archived block sums of the scorecard. Box: quartiles
and median over the 77 sites; whiskers: 5th to 95th percentile; dots: the sites outside; black
diamond: the mean over sites, which is the value of the scorecard (Table 2).

Exception to the specification, for scientific correctness: the score axis is logarithmic. The
sites span 1.5 to 101%, and the differences between models are small against that spread.
"""

import _fig3 as F
import _paper as P
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import FixedLocator, FuncFormatter, NullLocator

LEAD = 1
TICKS = [2, 5, 10, 20, 50, 100]


def main():
    index = F.site_index()
    values = {model: F.site_scores(model, LEAD) for model in P.MODELS}
    fig, ax = P.st.figure(P.st.SINGLE_COLUMN)
    black = P.ROLE_COLORS["observed"]
    for row, (model, v) in enumerate(values.items()):
        c = F.color(model)
        ax.boxplot(
            v,
            positions=[row],
            orientation="horizontal",
            widths=0.62,
            whis=(5, 95),
            patch_artist=True,
            manage_ticks=False,
            boxprops=dict(facecolor=c, edgecolor=c, alpha=0.55, linewidth=0.6),
            medianprops=dict(color=black, linewidth=0.9),
            whiskerprops=dict(color=c, linewidth=0.8),
            capprops=dict(color=c, linewidth=0.8),
            flierprops=dict(
                marker="o", markersize=1.6, markerfacecolor=c, markeredgecolor="none", alpha=0.8
            ),
        )
        ax.plot(v.mean(), row, ls="none", marker="D", markersize=3.2, color=black, zorder=4)
    ax.set_xscale("log")
    ax.set(xlim=(1.3, 120), ylim=(len(values) - 0.4, -0.6), xlabel=F.LABEL)
    ax.xaxis.set_major_locator(FixedLocator(TICKS))
    ax.xaxis.set_major_formatter(FuncFormatter(lambda x, _: f"{x:g}"))
    ax.xaxis.set_minor_locator(NullLocator())
    ax.set_yticks(range(len(values)), [P.MODELS[m][0] for m in values])
    P.st.style_axis(ax, grid="x")
    ax.tick_params(axis="y", length=0)
    handles = [Patch(facecolor=P.ROLE_COLORS[r], alpha=0.55, lw=0) for r in P.ROLE_NAMES]
    handles.append(Line2D([], [], ls="none", marker="D", markersize=3.2, color=black))
    P.st.add_bottom_legend(
        ax,
        handles=handles,
        labels=[*P.ROLE_NAMES.values(), "mean over sites"],
        ncol=2,
        anchor_y=-0.16,
        bottom=0.27,
    )
    fig.subplots_adjust(left=0.43, right=0.975, top=0.985)
    data = pd.concat(
        [
            pd.DataFrame(
                {
                    "model": P.MODELS[m][0],
                    "role": P.ROLE_NAMES[P.MODELS[m][1]],
                    "lead_days": LEAD,
                    "site": index,
                    "site_scaled_crps_pct": v,
                }
            )
            for m, v in values.items()
        ],
        ignore_index=True,
    )
    data["mean_over_sites_pct"] = data.groupby("model").site_scaled_crps_pct.transform("mean")
    assert np.isfinite(data.site_scaled_crps_pct).all() and len(data) == 13 * 77
    P.save(fig, "fig3c_ladder_sites", data=data.sort_values(["site"], kind="stable").round(4))


if __name__ == "__main__":
    main()
