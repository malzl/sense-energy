"""Draw the sensitivity of the inpatient temperature contrasts from the audited Jesson bounds."""

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT / "code/scripts/findings_deck"))
from _fd import ASH, COLD, STONE, TEXT_ORANGE, WIDTH, figure, title  # noqa: E402


def main():
    source = ROOT / "results/experiments/causal_policy/continuous_jesson_sensitivity.csv"
    bounds = pd.read_csv(source).query("group == 'inpatient'")
    gammas = [1, 1.25, 1.5, 2]
    fig, axes = figure(WIDTH, 53.0, ncols=2, sharey=True)
    fig.set_layout_engine(None)
    fig.subplots_adjust(left=0.105, right=0.975, top=0.85, bottom=0.21, wspace=0.22)
    for ax, (temperature, heading, ink) in zip(
        axes,
        [
            (-3, "Cold days (below −2 °C)", COLD),
            (25, "Hot days (24 °C or more)", TEXT_ORANGE),
        ],
        strict=True,
    ):
        curve = bounds.loc[bounds.bin_mid_c.eq(temperature)].set_index("gamma").loc[gammas]
        ax.axvline(0, color=ASH, lw=0.85, linestyle=(0, (3, 2)))
        ax.grid(axis="x", color=STONE, linewidth=0.35)
        for i, row in enumerate(curve.itertuples()):
            lo, hi = row.twosided_contrast_lo_pct, row.twosided_contrast_hi_pct
            if lo == hi:
                ax.plot(lo, i, "o", markersize=3.5, color=ink)
                label = f"{lo:+.2f}"
            else:
                ax.plot([lo, hi], [i, i], color=ink, linewidth=1.8, marker="|", markersize=5)
                label = f"{lo:+.2f} to {hi:+.2f}"
            ax.annotate(
                label.replace("-", "−"),
                ((lo + hi) / 2, i),
                xytext=(0, 3.2),
                textcoords="offset points",
                ha="center",
                va="bottom",
                color=ink,
                fontsize=6.5,
            )
        ax.set(xlim=(-5, 45), ylim=(3.45, -0.75), xticks=[0, 10, 20, 30, 40])
        ax.set_yticks(range(len(gammas)), [f"Γ = {gamma:g}" for gamma in gammas])
        ax.tick_params(axis="y", length=0)
        ax.spines["left"].set_visible(False)
        title(ax, heading)
    fig.text(0.54, 0.042, "Change in daily mean grid import (%)", ha="center", fontsize=6.8)
    target = HERE / "figures" / "gamma.pdf"
    target.parent.mkdir(exist_ok=True)
    fig.savefig(
        target,
        metadata={
            "Title": "Jesson sensitivity bounds for inpatient grid import",
            "CreationDate": None,
        },
    )
    plt.close(fig)


if __name__ == "__main__":
    main()
