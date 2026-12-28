"""Aggregate evidence only. Compare the three shared exposure counts."""

from pathlib import Path
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
import pandas as pd
import numpy as np

PAPER = Path(__file__).resolve().parents[4] / "results/papers"
NOTE = PAPER / "icml_forecast_families"
primary = pd.read_csv(NOTE / "tables/estimates.csv")
old = pd.read_csv(PAPER / "icml_forecast_transfer_tests/tables/dose.csv")
old["model"] = "bolt"
old["stage"] = old.dose.astype(str)
both = pd.concat([old, primary], ignore_index=True)
both = both[
    (both.metric == "gap_pp")
    & both.arm.isin(["fixed", "alternate"])
    & both.stage.isin(["1", "4", "16"])
]
assert len(both) == 36
both[["model", "source", "arm", "stage", "value", "lo", "hi"]].to_csv(
    NOTE / "tables/shared_epochs.csv", index=False
)
plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 9,
        "text.color": "#19334B",
        "axes.labelcolor": "#19334B",
        "xtick.color": "#35546A",
        "ytick.color": "#35546A",
        "pdf.fonttype": 42,
        "axes.spines.top": False,
        "axes.spines.bottom": False,
        "axes.spines.right": False,
        "axes.spines.left": False,
    }
)
fig, axs = plt.subplots(2, 3, figsize=(7.1, 3.8), sharey=True)
fig.subplots_adjust(left=0.1, right=0.99, top=0.81, bottom=0.14, hspace=0.37, wspace=0.22)
for j, (name, model) in enumerate(
    [("bolt", "Chronos-Bolt Tiny"), ("t3", "TimesFM 3.0"), ("t0", "T0 gamma")]
):
    axs[0, j].set_title(model, weight="bold", size=10, pad=6)
    for i, (src, label) in enumerate([("sense", "SENSE"), ("uci", "Portugal")]):
        a = axs[i, j]
        sub = both[(both.source == src) & (both.model == name)]
        a.set_axisbelow(True)
        a.grid(axis="y", color="#DDE4E7", linewidth=0.65)
        a.axhline(0, color="#8698A4", lw=0.8)
        a.tick_params(length=0, pad=3, labelsize=8)
        for arm, c, lab, m, dx in [
            ("fixed", "#B24017", "16:30 only", "o", -0.045),
            ("alternate", "#007475", "Alternating issue times", "s", 0.045),
        ]:
            v = sub[sub.arm == arm].set_index("stage").loc[["1", "4", "16"]]
            a.errorbar(
                np.arange(3) + dx,
                v.value,
                yerr=[v.value - v.lo, v.hi - v.value],
                color=c,
                fmt=m + "-",
                lw=1.35,
                elinewidth=1.1,
                ms=4.2,
                markeredgewidth=0.9,
                capsize=2,
                label=lab,
            )
        a.set_xticks(range(3), ["1", "4", "16"])
        a.set_xlim(-0.23, 2.23)
        if j == 0:
            a.set_ylabel(label, weight="bold", fontsize=9, labelpad=7)
        a.yaxis.set_major_locator(MaxNLocator(nbins=5, steps=[1, 2, 2.5, 5, 10]))
axs[0, 0].set_ylim(min(-3, both.lo.min() - 1), both.hi.max() + 1.0)
fig.legend(
    *axs[0, 0].get_legend_handles_labels(),
    loc="upper center",
    frameon=False,
    ncol=2,
    bbox_to_anchor=(0.5, 1.005),
    fontsize=9,
)
fig.text(0.53, 0.02, "Number of epochs", ha="center", size=9)
fig.savefig(NOTE / "epochs.pdf", metadata={"Creator": "Forecast comparison", "CreationDate": None})
