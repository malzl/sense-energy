import _fig2 as F
import _paper as P
import numpy as np
import pandas as pd
from common_paper import save
from matplotlib.ticker import MultipleLocator


def main():

    grid = F.score_grid("crps").loc[F.LADDER]
    data = (
        grid.rename_axis("model")
        .reset_index()
        .melt(id_vars="model", var_name="lead", value_name="crps")
        .assign(name=lambda d: d.model.map(F.name), role=lambda d: d.model.map(F.role))
    )
    data["drawn"] = data.crps.notna()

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
    ax.set_ylabel("CRPS (% of mean import)")
    handles, labels = F.model_legend(shown)
    labels = [
        s.replace("weekly analogue", "weighted mean\nover eight weeks")
        .replace("long-history features", "52 weeks")
        .replace("with holiday class", "holidays as Sundays")
        for s in labels
    ]
    P.st.add_bottom_legend(
        ax, handles=handles, labels=labels, lowercase=False, ncol=2, anchor_y=-0.22, bottom=0.36
    )
    fig.subplots_adjust(left=0.17, right=0.97, top=0.97)
    save(fig, "fig2b_lead", data=data.round(4))
    with pd.option_context("display.width", 160):
        print(grid.rename(index=F.name).round(2).to_string())


if __name__ == "__main__":
    main()
