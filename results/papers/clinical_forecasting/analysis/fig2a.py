"""Seasonal profiles across clinical site types."""

import numpy as np
from common_paper import save, st
from season import groups, legend, profile

tab = profile()
fig, ax = st.figure()
for group, c, m in groups:
    p = tab[tab.group == group]
    ax.plot(
        p.month,
        p.median_pct,
        marker=m,
        color=st.COLORS[c],
        label=group,
        mec="white",
        mew=0.35,
        ms=4,
        lw=1.35,
    )
ax.set_xticks(np.arange(1, 13), list("JFMAMJJASOND"))
ax.set(xlabel="Month", ylabel="Daily import (% of weekday mean)", xlim=(0.65, 12.35))
st.reference_line(ax, 100)
ax.grid(True, axis="y", alpha=st.GRID_ALPHA, lw=st.GRID_LINEWIDTH)
legend(fig)
save(fig, "fig2a_month", tab.round(4))
