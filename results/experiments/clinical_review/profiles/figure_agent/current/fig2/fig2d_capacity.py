"""Fig. 2d (new; data of the earlier optional 2e): mean grid demand against agreed capacity.

Mean grid demand (kW, June 2023 to May 2025, as b and c) against the agreed electrical capacity
of the site (kVA, ERIC 2023/24 site return, ``estate.load_eric`` via ``old.capacity``), both
logarithmic; vertical axis shared with b and c. One value per site from the site's own return
(no meter-level capacity exists): positive entries only, 51 sites (11 of 11 acute hospitals,
19 of 26 other inpatient sites, 21 of 40 other clinical sites; 40-8,000 kVA). Left out: ten
recorded zero, one "Not Applicable", 15 without a return. Nothing is filled or interpolated.

No line of equal kW and kVA is drawn: the capacity is contracted, may cover several connections
and is in kVA, while the meters may cover only part of a site; the axes are not commensurate.

The public data file holds group aggregates only (capacity there to three significant figures).
"""

import numpy as np
import pandas as pd
from _fig2_shared import (
    CHP_STATES,
    LABEL,
    LABELS,
    OLD,
    D,
    N,
    capacity,
    private_csv,
    row_panel,
    scatter,
    sites,
    summary,
)

NAME = "fig2d_capacity"
XLIM = (20.0, 20_000.0)


def main():
    s = sites()
    c = capacity(s).copy()  # asserts n = 51 (11/19/21), 40-8,000 kVA, exclusions 10/1/15
    assert c.capacity_kva.between(*XLIM).all()
    fig, ax = row_panel()
    ax.set_xscale("log")
    ax.set_xlim(*XLIM)
    D.log_axis(ax.xaxis, 2, 4)
    scatter(ax, c, "capacity_kva")
    ax.set_xlabel(LABELS["kva"], fontsize=LABEL, labelpad=2)

    earlier = pd.read_csv(OLD / "out/fig2e_capacity_data.csv")
    for group, part in c.groupby("group"):
        np.testing.assert_allclose(
            np.sort(part.capacity_kva.map(lambda v: float(f"{v:.2g}"))),
            np.sort(earlier.loc[earlier.group.eq(group), "capacity_kva"]),
        )
    states = c.chp.value_counts().reindex(CHP_STATES, fill_value=0).to_dict()
    private_csv(
        c[["group", "chp", "capacity_kva", "mean_kw"]].sort_values(["group", "capacity_kva"]), NAME
    )
    N.save(fig, NAME, summary(c, "mean_kw", ["capacity_kva"]))
    print("CHP states at the 51 sites:", states)


if __name__ == "__main__":
    main()
