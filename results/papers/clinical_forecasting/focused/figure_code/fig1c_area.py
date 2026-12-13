"""Fig. 1c: mean power imported from the grid against gross internal area (both logarithmic).

Data: the frozen ``figures/fig1c_area_data.csv`` of the draft (the 62 sites with an area in the
2023/24 Estates Returns Information Collection: floor area in m2, mean import over 1 June 2023 to
31 May 2025 in kW, site group). Colours and symbols of the three site groups as in panel b; the
squares are drawn first so that no triangle hides under one. Thin white edges keep overlapping
points apart and are narrow so that the colours stay saturated at print size.
"""

import _descriptive as D
import pandas as pd
from _descriptive import N
from matplotlib.lines import Line2D


def main():
    data = pd.read_csv(D.FROZEN / "fig1c_area_data.csv")
    assert len(data) == 62 and set(data.type) == set(N.GROUP3_ORDER)
    fig, ax = N.panel("half", D.ROW["fig1_bottom"], legend_rows=1)
    N.style_axis(ax)
    ax.set_xscale("log")
    ax.set_yscale("log")
    # Drawing order for visibility only: squares (largest) at the bottom, triangles on top.
    for z, group in enumerate(["other inpatient", "acute", "other clinical"]):
        p = data[data.type.eq(group)]
        ax.plot(
            p.floor,
            p.mean_kw,
            ls="none",
            marker=N.GROUP3_MARKER[group],
            ms=N.MARKER,
            mfc=N.GROUP3[group],
            mec="white",
            mew=N.MARKER_EDGE * 0.6,
            zorder=3 + z,
        )
    ax.set_xlim(250, 260_000)
    ax.set_ylim(0.2, 3000)
    D.log_axis(ax.xaxis, 3, 5)
    D.log_axis(ax.yaxis, 0, 3)
    ax.set_xlabel(N.LABELS["floor_area"])
    ax.set_ylabel(N.LABELS["import_kw"])

    handles = [
        Line2D(
            [],
            [],
            ls="none",
            marker=N.GROUP3_MARKER[g],
            ms=N.MARKER,
            mfc=N.GROUP3[g],
            mec="white",
            mew=N.MARKER_EDGE * 0.6,
        )
        for g in N.GROUP3_ORDER
    ]
    N.legend_below(fig, handles, N.GROUP3_ORDER, handlelength=1.0)
    N.save(fig, "fig1c_area", data.rename(columns={"floor": "floor_m2", "type": "group"}))


if __name__ == "__main__":
    main()
