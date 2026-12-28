"""Public tasks: change of each path loss when the reconciled paths replace two training-free references."""
import numpy as np
import pandas as pd
from _common import EXP, FIG, style

LOSSES = {"es": "energy\nscore", "des": "energy score\nof increments", "vs05": "variogram\nscore",
          "cumsum_crps": "CRPS of\nthe total", "max_crps": "CRPS of\nthe maximum", "fpt_crps": "CRPS of the\nfirst passage"}
REFERENCES = {"baron": ("history AR(1) copula", style.ROLE_COLORS["simple_baseline"]),
              "asktwice": ("difference-query copula", style.ROLE_COLORS["classical_model"])}

style.configure_matplotlib()
r = pd.read_csv(EXP / "public/ratios_base.csv")
wide = r.pivot(index="task", columns="method", values=list(LOSSES))
fig, ax = style.figure(style.WIDE_SHORT)
rng = np.random.default_rng(0)
rows = []
for i, loss in enumerate(LOSSES):
    for k, (ref, (label, color)) in enumerate(REFERENCES.items()):
        d = 100 * (wide[(loss, "recon")] / wide[(loss, ref)] - 1).dropna().to_numpy()
        x = i + (k - 0.5) * 0.36
        parts = ax.violinplot(d, positions=[x], widths=0.3, showextrema=False)
        for b in parts["bodies"]:
            b.set_facecolor(color)
            b.set_alpha(0.25)
            b.set_linewidth(0)
        ax.scatter(x + rng.uniform(-0.06, 0.06, len(d)), d, s=5, color=color, linewidths=0, alpha=0.8,
                   label=label if i == 0 else None)
        log = np.log1p(d / 100)
        bs = [log[rng.integers(0, len(log), len(log))].mean() for _ in range(3999)]
        lo, hi = 100 * np.expm1(np.quantile(bs, [0.025, 0.975]))
        mean = 100 * np.expm1(log.mean())
        ax.errorbar([x], [mean], yerr=[[mean - lo], [hi - mean]], color="black", linewidth=style.LINEWIDTH["reference"],
                    marker="D", markersize=4, markerfacecolor="white", markeredgecolor="black", capsize=0)
        rows.append(dict(loss=loss, reference=ref, tasks=len(d), mean_change_pct=mean, lo=lo, hi=hi))
style.reference_line(ax, 0)
ax.set_xticks(range(len(LOSSES)))
ax.set_xticklabels(LOSSES.values())
ax.set_ylabel("Change of the task loss with\nreconciled paths (%)")
ax.set_ylim(-80, 25)
style.add_bottom_legend(ax, anchor_y=-0.32, bottom=0.36)
style.save_figure(fig, FIG / "public_losses", data=pd.DataFrame(rows))
