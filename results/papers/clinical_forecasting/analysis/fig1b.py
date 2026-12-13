"""Site types and scale of imports. Inpatient denotes a recorded inpatient use."""

import numpy as np
import pandas as pd
from common_paper import P, load_sites, save, st
from fig1b_site_size import offsets
from matplotlib.lines import Line2D
from matplotlib.ticker import FuncFormatter

_, _, s = load_sites()
f, ax = st.figure(st.SQUARE)
ax.set_xscale("log")
labels = []
rows = []
for i, u in enumerate(P.USE_CLASS_ORDER):
    g = s[s.use == u]
    lab = [
        "Acute hospital",
        "Community hospital",
        "Mental health",
        "Mixed or other\ninpatient care",
        "Other clinical",
    ][i]
    labels.append(f"{lab}\n(n = {len(g)})")
    col = P.GROUP_COLORS[g.group.iloc[0]]
    y = i + offsets(np.log10(g.mean_kw.to_numpy()))
    for j in (True, False):
        m = g.chp.eq(j).to_numpy()
        ax.scatter(
            g.mean_kw[m],
            y[m],
            s=20,
            facecolors="white" if j else col,
            edgecolors=col if j else "white",
            lw=1 if j else 0.4,
        )
    rows.append(g.assign(row=i, offset=y - i)[["mean_kw", "use", "row", "offset", "chp"]])
ax.set_xlim(0.2, 3000)
ax.xaxis.set_major_formatter(FuncFormatter(lambda x, _: f"{x:,.0f}" if x >= 1 else f"{x:g}"))
ax.set_yticks(range(5), labels)
ax.set_ylim(4.5, -0.5)
ax.tick_params(axis="y", length=0)
ax.set_xlabel("Mean grid import (kW)")
ax.grid(True, axis="x", alpha=st.GRID_ALPHA, lw=st.GRID_LINEWIDTH)
h = Line2D([], [], marker="o", ls="none", mfc="white", mec=st.COLORS["grey"], ms=4.5)
f.subplots_adjust(left=0.335, right=0.975, bottom=0.22, top=0.965)
f.legend([h], ["combined heat and power reported"], loc="lower center", frameon=False)
save(f, "fig1b_scale", pd.concat(rows).round(5))
