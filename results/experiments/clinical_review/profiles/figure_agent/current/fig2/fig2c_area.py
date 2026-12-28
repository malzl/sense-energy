"""Fig. 2c (old 2d): mean grid demand against gross internal area.

Mean grid demand (kW, June 2023 to May 2025, as b) against gross internal area (m², ERIC
2023/24) at the 62 sites with a positive floor area, both logarithmic; vertical axis shared with
b and d. Site group by colour and shape, CHP state by ring / fill / open face (11 reported units,
46 zero, 5 unknown among the 62); the key is common to b-d (``fig2_key``).

Values are asserted against the earlier panel's data (floor area there rounded to three
significant figures). The public data file holds group aggregates only.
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
    private_csv,
    row_panel,
    scatter,
    sites,
)
from _fig2_shared import summary as summarise

NAME = "fig2c_area"
XLIM = (250.0, 260_000.0)


def main():
    s = sites()
    f = s[s.floor_m2.notna()].copy()
    assert len(f) == 62 and f.chp.value_counts().reindex(CHP_STATES).tolist() == [11, 46, 5]
    assert f.floor_m2.between(*XLIM).all() and f.floor_m2.gt(0).all()
    fig, ax = row_panel()
    ax.set_xscale("log")
    ax.set_xlim(*XLIM)
    D.log_axis(ax.xaxis, 3, 5)
    scatter(ax, f, "floor_m2")
    ax.set_xlabel(LABELS["floor"], fontsize=LABEL, labelpad=2)

    earlier = pd.read_csv(OLD / "out/fig2d_area_data.csv")
    mine = f.assign(floor_m2=f.floor_m2.map(lambda v: float(f"{v:.3g}")))
    mine = mine.sort_values(["group", "floor_m2", "mean_kw"]).reset_index(drop=True)
    earlier = earlier.sort_values(["group", "floor_m2", "mean_kw"]).reset_index(drop=True)
    assert (mine.group == earlier.group).all() and (mine.chp == earlier.chp).all()
    np.testing.assert_allclose(mine.floor_m2, earlier.floor_m2)
    np.testing.assert_allclose(mine.mean_kw.round(4), earlier.mean_kw, atol=1e-4)

    private_csv(f[["group", "chp", "floor_m2", "mean_kw"]].sort_values(["group", "floor_m2"]), NAME)
    N.save(fig, NAME, summarise(f, "mean_kw", ["floor_m2"]))


if __name__ == "__main__":
    main()
