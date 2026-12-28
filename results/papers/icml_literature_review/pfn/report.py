"""Evaluate the same fixed rule across domains and produce the pilot figure."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import textwrap

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D

D = Path(__file__).resolve().parent
df = pd.read_csv(D / "results.csv")
main = ["Public time", "Public groups", "SENSE time", "SENSE trusts"]
rows = []
for panel, src in [("main", main), ("with stress test", main + ["Mixed providers"])]:
    for metric in ["crps", "mae", "fixed", "total", "children"]:
        z = df[(df.metric == metric) & df.source.isin(src)]
        w = z.pivot(index=["source", "history"], columns="comparison", values="relative_to_BU")
        for n in [0, 4, 8, 16, 32]:
            values = w if not n else w.loc[(slice(None), n), :]
            ratio = np.exp(np.log(values).mean())
            assert np.isclose(ratio["Bottom up"], 100.0)
            classical = ratio[
                ~ratio.index.str.startswith(
                    ("Seed", "Prior", "CRPS", "Hindsight", "Best fixed", "Unreconciled")
                )
            ]
            for k, val in ratio.items():
                rows.append(
                    dict(
                        panel=panel,
                        history=n,
                        metric=metric,
                        rule=k,
                        relative_to_BU=val,
                        best_single=classical.idxmin(),
                        reduction_vs_best_single=100 * (1 - val / classical.min()),
                        largest_excess_pct=100 * ((values[k] / values["Best fixed"]).max() - 1),
                    )
                )
single = pd.DataFrame(rows)
single.to_csv(D / "single_rule.csv", index=False, float_format="%.7f")
p = single[(single.history == 0) & (single.metric == "crps") & (single.panel == "main")]
print(
    p[~p.rule.str.startswith("Seed")]
    .sort_values("relative_to_BU")
    .head(9)
    .round(3)
    .to_string(index=False)
)
p = p.set_index("rule")
gain = p.loc["CRPS model", "reduction_vs_best_single"]
assert p.loc["CRPS model", "best_single"] == "Variance shrink bounded"
ink = "#112d40"
slate = "#455f70"
teal = "#007569"
orange = "#b54a26"
grid = "#d9e3e7"
plt.rcParams.update(
    {"pdf.fonttype": 42, "font.family": "DejaVu Sans", "text.color": ink, "font.size": 10}
)
fig = plt.figure(figsize=(8.27, 11.69))


def txt(x, y, s, size=10, color=ink, b=False, ha="left"):
    fig.text(
        x,
        y,
        s,
        ha=ha,
        va="top",
        fontsize=size,
        color=color,
        weight="bold" if b else "normal",
        linespacing=1.38,
    )


def para(y, s, width=99, size=9.6, color=ink):
    txt(0.073, y, textwrap.fill(s, width, break_on_hyphens=False), size, color)


def line(y, c=grid):
    fig.add_artist(Line2D([0.073, 0.927], [y, y], color=c, lw=0.8, transform=fig.transFigure))


txt(0.073, 0.959, "SENSE    /    FORECAST RECONCILIATION", 9, teal, True)
txt(0.927, 0.959, "17 December 2026     /     Exploratory analysis", 8.7, slate, ha="right")
line(0.935, teal)
txt(0.073, 0.908, "Learning to reconcile forecasts across domains", 16.4, ink, True)
para(
    0.858,
    "We trained an attention model on synthetic forecast errors. Given earlier errors and a new forecast discrepancy, it estimates how much to adjust the total and its components. We used the same model for all datasets.",
    95,
    10,
)
txt(0.073, 0.782, "a    Forecast accuracy with eight past errors", 12.3, teal, True)
para(
    0.754,
    "Points show the reduction in the continuous ranked probability score (CRPS) against each comparison method. Positive values favour the model. Lines show paired 95% intervals.",
    102,
    9.45,
    slate,
)
sel = df[(df.history == 8) & (df.metric == "crps")].set_index(["source", "comparison"])
for i, (k, name, count) in enumerate(
    zip(
        main,
        ["Public time periods", "Public groups", "Hospital time periods", "NHS trusts"],
        ["28 tasks", "6 groups", "77 sites", "12 trusts"],
    )
):
    y = 0.637 - i * 0.042
    txt(0.074, y + 0.014, name, 9.6, ink, True)
    txt(0.074, y - 0.003, count, 8.35, slate)
for j, (base, title, c) in enumerate(
    [
        ("Bottom up", "Against bottom-up", teal),
        ("MinT shrink", "Against MinT with shrinkage", orange),
    ]
):
    x = 0.345 + 0.305 * j
    txt(x + 0.13, 0.694, title, 9.5, c, True, "center")
    ax = fig.add_axes([x, 0.49, 0.263, 0.168])
    ax.set_ylim(3.5, -0.5)
    ax.set_xlim(-4, 7)
    ax.set_xticks([-3, 0, 3, 6], ["−3%", "0", "3%", "6%"])
    ax.tick_params(length=0, pad=3, labelsize=8.5, labelcolor=slate)
    ax.set_yticks([])
    for spine in ax.spines.values():
        spine.set_visible(False)
    for t in [-3, 0, 3, 6]:
        ax.axvline(t, lw=0.94 if t == 0 else 0.6, color=slate if t == 0 else grid, zorder=1)
    for i, src in enumerate(main):
        a = sel.loc[(src, base)]
        ax.plot([a.crps_lo, a.crps_hi], [i, i], color=c, lw=1.6)
        ax.scatter(
            a.crps_model_reduction,
            i,
            marker="D",
            s=24,
            color=c,
            edgecolor="white",
            linewidth=0.65,
            zorder=3,
        )
para(
    0.454,
    "On public time series the model improved on MinT in 24 of 28 tasks. Bottom-up gave a lower average CRPS. The six public groups cover only three datasets, so their intervals give limited evidence about performance on other datasets.",
    101,
    9.4,
)
txt(0.073, 0.375, "b    The cost of using a single rule", 12.3, teal, True)
para(
    0.346,
    "We gave each of the four panels above and each history length (4, 8, 16 or 32 errors) equal weight. Scores are geometric means relative to bottom-up. Lower values are better.",
    101,
    9.45,
    slate,
)
for i, (k, v) in enumerate(
    [
        ("Bottom up", "Bottom-up"),
        ("Variance shrink bounded", "Best single statistical rule"),
        ("CRPS model", "Model trained on synthetic errors"),
        ("Best fixed", "Best statistical rule per panel and history, in hindsight"),
    ]
):
    y = 0.291 - i * 0.032
    txt(0.076, y, v, 9.55, teal if i == 2 else ink, i == 2)
    txt(0.922, y, f"{p.loc[k, 'relative_to_BU']:.3f}", 9.7, teal if i == 2 else ink, True, "right")
    line(y - 0.022)
para(
    0.15,
    f"The model reduced CRPS by {gain:.2f}% against the best single statistical rule. This small difference gives little reason to replace a simple rule for a single total. The pilot did not test multiple overlapping constraints.",
    101,
    9.4,
)
line(0.078)
para(
    0.062,
    "SENSE electricity imports and custom tasks derived from fev-bench. Intervals reweight trusts or public dataset families. The two hospital panels use the same underlying readings.",
    114,
    8.25,
    slate,
)
fig.savefig(D / "reconciliation.pdf", metadata={"Title": "Forecast reconciliation across domains"})
plt.close(fig)
