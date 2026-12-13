"""Compare day-ahead point errors and interval coverage in common test readings."""

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from figures_benchmark import benchmark_scores

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT / "code/scripts/deck"))
import _deck as style  # noqa: E402


def main():
    labels = {
        "last_reading": "Last reading",
        "climatology": "Site climatology",
        "weekly_persistence": "Weekly persistence",
        "seasonal_ema": "Seasonal exponential average",
        "seasonal_sarima": "Seasonal ARIMA",
        "lear": "LEAR model",
        "lgb_q_load": "Tree-based model, meter only",
        "chronos2_c8192": "Chronos-2",
        "t0gamma_all_history": "T0-gamma",
        "timestral_c32768": "Timestral",
        "chronos3_c32768": "Chronos-3 Base",
        "large_c32768": "Chronos-3 Large",
    }
    data = benchmark_scores([1]).set_index("model").loc[list(labels)]
    style.setup()
    fig = plt.figure(figsize=(145.6 * style.MM, 53 * style.MM))
    y = np.arange(len(data))
    for metric, x, width, left, right, ticks, title, colour in [
        (
            "site_nmae",
            0.285,
            0.29,
            0,
            54,
            [0, 10, 20, 30, 40, 50],
            "Mean absolute error (% of site mean)",
            style.BLUE,
        ),
        (
            "coverage80",
            0.65,
            0.326,
            59,
            96,
            [60, 70, 80, 90],
            "Readings inside the 80% interval (%)",
            style.TEXT_TEAL,
        ),
    ]:
        ax = fig.add_axes([x, 0.115, width, 0.745])
        fig.text(x, 0.962, title, fontsize=6.6, va="top", weight="bold")
        ax.set(xlim=(left, right), ylim=(len(y) - 0.45, -0.55), xticks=ticks, yticks=y)
        if metric == "site_nmae":
            ax.set_yticklabels(labels.values(), fontsize=6.4)
        else:
            ax.set_yticklabels([])
            ax.axvline(80, color=style.ASH, ls=(0, (3, 2)), lw=0.75)
        for boundary in (2.5, 6.5):
            ax.axhline(boundary, color=style.STONE, lw=0.5)
        ax.grid(axis="x")
        ax.spines["left"].set_visible(False)
        ax.tick_params(axis="y", length=0, pad=5)
        ax.scatter(data[metric], y, s=12, color=colour, zorder=3)
        for i, value in enumerate(data[metric]):
            ax.annotate(
                f"{value:.1f}",
                (value, i),
                xytext=(3.6, 0),
                textcoords="offset points",
                va="center",
                fontsize=6.0,
                bbox=dict(fc="white", ec="none", pad=0.1),
            )
    fig.savefig(
        HERE / "figures/accuracy.pdf",
        metadata={"Title": "Day-ahead absolute error and coverage", "CreationDate": None},
    )
    plt.close(fig)


if __name__ == "__main__":
    main()
