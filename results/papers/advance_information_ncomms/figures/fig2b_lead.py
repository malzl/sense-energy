"""Figure 2b: how forecast error grows with lead, from reference rules to Chronos-3 Large.

Site-scaled WIS (%, sites weighted equally; definition in ``_fig2``) of each model of the ladder
(``_fig2.LADDER``, one model per role: weekly analogue, kernel density with holiday class,
LightGBM with long-history features, Chronos-3 Large with all history up to 32,768 half-hours) at
leads of 1, 2, 7 and 14 days, one line per model, every eligible test case at each lead (own-origin
eligibility: 25,377 to 25,474 site-days). Lead on a log axis. Colours by role, markers within a
role. All models, with paired differences and intervals, are in Table 1.

Missing forecasts: a lead without a forecast file leaves a gap (the line breaks); a model without
any file is left out of the plot and the legend; the data file marks both (``drawn`` = False).

Source: ``fig2_scores/summary.csv`` (the v2 scorer's summary).
"""

import _fig2 as F
import _paper as P
import numpy as np
import pandas as pd
from matplotlib.ticker import MultipleLocator


def main():
    F.check_fresh()
    grid = F.score_grid("wis").loc[F.LADDER]
    data = (
        grid.rename_axis("model")
        .reset_index()
        .melt(id_vars="model", var_name="lead", value_name="wis")
        .assign(name=lambda d: d.model.map(F.name), role=lambda d: d.model.map(F.role))
    )
    data["drawn"] = data.wis.notna()

    fig, ax = P.st.figure(P.st.SINGLE_COLUMN)
    leads = np.array(F.LEADS, dtype=float)
    shown = []
    for key in F.LADDER:
        v = grid.loc[key].to_numpy(dtype=float)
        if np.isnan(v).all():
            continue
        shown.append(key)
        ax.plot(
            leads,
            v,
            color=F.color(key),
            lw=P.st.LINEWIDTH["primary" if key == F.REFERENCE else "secondary"],
            marker=F.marker(key),
            ms=P.st.MARKER_SIZE,
            mec="white",
            mew=P.st.MARKER_EDGE,
            zorder=3 if key == F.REFERENCE else 2,
        )
    ax.set_xscale("log")
    ax.set_xticks(leads, [f"{x:g}" for x in leads])
    ax.minorticks_off()
    ax.set_xlim(0.85, 16.5)
    top = np.nanmax(grid.to_numpy(dtype=float))
    ax.set_ylim(0, 2.0 * np.ceil(1.05 * top / 2.0))
    ax.yaxis.set_major_locator(MultipleLocator(2))
    ax.grid(True, axis="y", which="major", linewidth=P.st.GRID_LINEWIDTH, alpha=P.st.GRID_ALPHA)
    ax.set_xlabel("Lead (days)")
    ax.set_ylabel(F.WIS_LABEL)
    handles, labels = F.model_legend(shown)
    P.st.add_bottom_legend(
        ax, handles=handles, labels=labels, lowercase=False, ncol=2, anchor_y=-0.22, bottom=0.36
    )
    fig.subplots_adjust(left=0.17, right=0.97, top=0.97)
    F.pin_width(fig)
    P.save(fig, "fig2b_lead", data=data.round(4))
    with pd.option_context("display.width", 160):
        print(grid.rename(index=F.name).round(2).to_string())


if __name__ == "__main__":
    main()
