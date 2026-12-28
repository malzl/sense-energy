"""Hospital sites: change of each path score against the history-based rank shuffle, with 95% intervals."""
import pandas as pd
from _common import EXP, FIG, style

NAMES = {"peak_q": "daily peak", "shaved": "peak after discharge", "energy_q": "daily energy", "trough_q": "daily minimum",
         "ramp": "largest ramp", "range": "daily range", "broad": "breadth of the peak", "energy_score": "energy score",
         "variogram": "variogram score", "step_crps": "per-step CRPS"}
METHODS = {"schaake_recal": ("history shuffle, margins recalibrated on history", style.ROLE_COLORS["simple_baseline"]),
           "tomo": ("aggregate answers, per-step margins fixed", style.ROLE_COLORS["classical_model"]),
           "recon": ("aggregate answers, all answers reconciled", style.ROLE_COLORS["foundation_model"])}

style.configure_matplotlib()
p = pd.read_csv(EXP / "tomography/paired_variants_base_c8192_test_full.csv")
p = p[p.b.eq("schaake") & p.metric.isin(NAMES)]
fig, ax = style.figure(style.WIDE_SINGLE)
for k, (m, (label, color)) in enumerate(METHODS.items()):
    g = p[p.a == m].set_index("metric").reindex(list(NAMES))
    y = [i + (k - 1) * 0.24 for i in range(len(NAMES))]
    ax.errorbar(g.rel, y, xerr=[g.rel - g.rel_lo, g.rel_hi - g.rel], fmt="D", color=color, markersize=4,
                markerfacecolor="white", markeredgecolor=color, linewidth=style.LINEWIDTH["secondary"], label=label)
style.reference_line(ax, 0, axis="x")
ax.set_yticks(range(len(NAMES)))
ax.set_yticklabels(NAMES.values())
ax.invert_yaxis()
ax.set_xlabel("Change of the score against the history-based rank shuffle (%)")
style.add_bottom_legend(ax, ncol=1, anchor_y=-0.2, bottom=0.36)
style.save_figure(fig, FIG / "hospital_functionals", data=p)
