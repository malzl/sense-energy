"""Plot the distribution and weighting of the six-week peak-cut result."""

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from sense_energy.config import PROJECT_ROOT, REPORTS_DIR
from sense_energy.visualization import style


def main():
    source = REPORTS_DIR / "trust_transfer" / "historical_battery_ceiling.json"
    rows = json.loads(source.read_text())
    study = next(row for row in rows if row["history_weeks"] == 6)
    style.configure_matplotlib()
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(6.6, 2.9))
    fig.subplots_adjust(left=0.085, right=0.975, bottom=0.23, top=0.82, wspace=0.47)

    bands = study["trust_advantage_bins_pp"]
    counts = list(bands.values())
    bars = ax.bar(
        range(len(bands)),
        counts,
        color=["#B95B39"] + ["#126380"] * (len(bands) - 1),
        width=0.74,
        zorder=3,
    )
    ax.bar_label(bars, fontsize=9, padding=3)
    ax.set_xticks(
        range(len(bands)),
        ["<0", "0–<5", "5–<10", "10–<15", "15–<20", "≥20"],
        rotation=22,
        ha="right",
    )
    ax.set_yticks(np.arange(0, max(counts) + 2, 2))
    ax.set_ylim(0, max(counts) + 2)
    ax.set_xlabel("Gain over historical ceiling (percentage points)")
    ax.set_ylabel("Trusts")
    ax.set_title("A   Forecast gain across trusts", loc="left", fontweight="bold", fontsize=10)

    shares = study["share_of_attainable_cut_pct_by_largest_sites"]
    sizes = np.array([int(n) for n in shares])
    values = np.array(list(shares.values()))
    bx.plot(np.r_[0, sizes], np.r_[0, values], color="#126380", marker="o", ms=4.5, zorder=3)
    bx.plot([0, sizes[-1]], [0, 100], color="#8A969C", ls="--", lw=0.8)
    bx.annotate(
        f"Largest 10 sites\n{shares['10']:.0f}% of total",
        (10, shares["10"]),
        xytext=(21, shares["10"] - 20),
        fontsize=8.5,
        arrowprops=dict(arrowstyle="-", color="#45626D", lw=0.7),
    )
    bx.set(
        xlim=(0, sizes[-1] + 3),
        ylim=(0, 105),
        xticks=[0, 40, 80, sizes[-1]],
        yticks=[0, 25, 50, 75, 100],
        xlabel="Sites ranked by attainable cut",
        ylabel="Cumulative share (%)",
    )
    bx.set_title("B   Weight in the pooled result", loc="left", fontweight="bold", fontsize=10)

    for panel in (ax, bx):
        panel.set_axisbelow(True)
        panel.grid(axis="y", color="#DFE6E8", linewidth=0.6)
        panel.spines[["top", "right"]].set_visible(False)
    output = Path(PROJECT_ROOT) / "results" / "papers/trust_transfer" / "figures"
    output.mkdir(parents=True, exist_ok=True)
    fig.savefig(
        output / "trust_variation.pdf",
        metadata={"Title": "Variation in the six-week battery decision"},
    )
    plt.close(fig)


if __name__ == "__main__":
    main()
