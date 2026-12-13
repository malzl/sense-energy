"""ERIC gross internal area versus power imported from the grid."""

import numpy as np
from common_paper import load_sites, save, st
from matplotlib.ticker import FuncFormatter, NullLocator

_, _, s = load_sites()
x = s.dropna(subset=["floor"])
print(
    x.groupby("type").agg(
        n=("floor", "size"), floor=("floor", "median"), kw=("mean_kw", "median"), chp=("chp", "sum")
    )
)
print(
    s.groupby("type").mean_kw.agg(["size", "median", "sum"]),
    s.mean_kw.sum(),
    s[s.acute].mean_kw.sum() / s.mean_kw.sum(),
)
print(x.floor.corr(x.mean_kw, method="spearman"))
fig, ax = st.figure()
for g, c, m in [
    ("acute", "vermillion", "o"),
    ("other inpatient", "orange", "s"),
    ("other clinical", "black", "^"),
]:
    p = x[x.type == g]
    ax.scatter(p.floor, p.mean_kw, s=20, color=st.COLORS[c], marker=m, label=g, ec="white", lw=0.45)
ax.set(
    xscale="log",
    yscale="log",
    xlabel="Gross internal area (m²)",
    ylabel="Mean grid import (kW)",
    xlim=(250, 260000),
    ylim=(0.2, 3000),
)
for axis in [ax.xaxis, ax.yaxis]:
    axis.set_major_formatter(FuncFormatter(lambda x, _: f"{x:,.0f}" if x >= 1 else f"{x:g}"))
    axis.set_minor_locator(NullLocator())
ax.set_xticks([500, 2000, 10000, 50000, 150000])
ax.set_yticks([1, 10, 100, 1000])
fig.subplots_adjust(left=0.172, right=0.965, top=0.975, bottom=0.25)
fig.legend(loc="lower center", frameon=False, ncol=3, handlelength=1, columnspacing=1)
assert np.all(x.mean_kw > 0)
save(fig, "fig1c_area", x[["floor", "mean_kw", "type"]].round(4))
