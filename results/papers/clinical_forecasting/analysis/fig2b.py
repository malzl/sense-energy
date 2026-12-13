"""Distribution of the half-hour with highest imports on ordinary weekdays."""

import numpy as np
import pandas as pd
from common_paper import load_sites, save, st
from season import groups, legend

y, d, s = load_sites()
z = y[(d.pretest & d.kind.eq("weekday") & ~d.clock_change).to_numpy()]
# Split ties in proportion to the number of maxima in each hour.
daily = z == np.max(z, axis=1, keepdims=True)
mass = daily / np.maximum(daily.sum(axis=1, keepdims=True), 1)
h = mass.reshape(len(z), 24, 2, len(s)).sum(axis=(0, 2))
prob = 100 * h / h.sum(0)
assert np.allclose(prob.sum(0), 100)
rows = []
fig, ax = st.figure()
for group, c, _m in groups:
    p = prob[:, s.type.eq(group)].mean(1)
    print(group, "peak hour", p.argmax(), "share 8–18", p[8:18].sum(), "share 8-12", p[8:12].sum())
    ax.stairs(p, np.arange(25), baseline=None, lw=1.3, color=st.COLORS[c], label=group)
    for i, share in enumerate(p):
        rows.append(dict(group=group, hour=i, share_pct=share))
ax.set(
    xticks=np.arange(0, 25, 4),
    xlabel="Hour of day (local time)",
    ylabel="Weekday peaks in each hour (%)",
    xlim=(0, 24),
    ylim=(0, None),
)
ax.grid(True, axis="y", alpha=st.GRID_ALPHA, lw=st.GRID_LINEWIDTH)
legend(fig)
save(fig, "fig2b_timing", pd.DataFrame(rows).round(4))
