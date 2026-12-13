"""Render aggregate results for the CauKer hospital transfer and simulation probes."""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from cauker_hospital import OUT


def run():
    pairs = pd.read_csv(OUT / "contrasts.csv")
    sim = pd.read_csv(OUT / "known_effects.csv")
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.6))
    fig.subplots_adjust(left=0.09, right=0.985, top=0.74, bottom=0.27, wspace=0.7)
    fig.suptitle(
        "Synthetic pretraining in the hospital forecast study",
        x=0.045,
        ha="left",
        fontweight="bold",
        fontsize=18,
    )
    labels = {
        "history": "Summary features",
        "lags": "All daily lags",
        "random": "Random encoder",
        "shuffled": "Shuffled pretraining",
        "chronos": "Native Chronos-2",
    }
    for ax, (metric, title, xlabel) in zip(
        axes[:2],
        [
            ("brier", "Large-error warning", "Difference in Brier score"),
            ("nmae", "Daily import forecast", "Difference in error (pp)"),
        ],
        strict=True,
    ):
        d = pairs[pairs.metric.eq(metric)]
        y = np.arange(len(d))
        ax.hlines(y, d.lo, d.hi, color="#12766b", lw=2)
        ax.scatter(d.difference, y, color="#12766b", zorder=3)
        ax.set_yticks(y, d.reference.map(labels), fontsize=8)
        ax.invert_yaxis()
        ax.axvline(0, color="#555555", ls="--", lw=0.8)
        ax.set(title=title, xlabel=xlabel)
    ax = axes[2]
    d = sim.query("shared_shock==1.5 and truth==0")
    for idx, (method, vals) in enumerate(d.groupby("method")):
        x = np.arange(2) + (-0.08 if idx == 0 else 0.08)
        c = ["#3c597c", "#ab562e"][idx]
        ax.vlines(x, vals.p05, vals.p95, color=c, lw=2)
        ax.scatter(x, vals.mean_estimate, color=c, label=method)
    ax.axhline(0, ls="--", color="0.4", lw=0.8)
    ax.set_xticks([0, 1], ["0.25°C", "1.00°C"])
    ax.set(
        ylabel="Estimated slope (log-% per °C)",
        xlabel="Local temperature SD",
        title="Known zero effect",
    )
    ax.set_xlim(-0.4, 1.4)
    ax.legend(frameon=False, fontsize=8, loc="upper right")
    for ax in axes:
        ax.spines[["top", "right"]].set_visible(False)
    fig.text(
        0.045,
        0.085,
        "Left and middle: CauKer minus each comparator. Positive values indicate worse performance. Whiskers are paired 95% trust/date-block intervals.\nRight: 100 simulated estates with a shared shock. Whiskers span the 5th to 95th percentile of simulated group estimates.",
        size=9,
    )
    fig.savefig(OUT / "cauker_results.pdf")
    plt.close(fig)


if __name__ == "__main__":
    run()
