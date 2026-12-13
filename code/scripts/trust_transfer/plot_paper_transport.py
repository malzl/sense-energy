"""Plot benchmark membership and six-week site error from the aggregate study results.

Run with the project's Python environment. The paired membership tree and interval
plot share row positions. The manuscript sets the page width, panel headings and
Chronos-2 colour; the rest of the typography follows the project's figure style.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt

from sense_energy.visualization import style

ROOT = Path(__file__).resolve().parents[3]
CHRONOS = "#126380"
INK = "#18282E"
MUTED = "#46575F"

# The last group is a subset of the additional sites. Retained and additional
# partition the enrolled sites, but some trusts contribute sites to both groups.
GROUPS = [
    ("All enrolled sites", 0, "heldout_results", None),
    ("Sites in the earlier benchmark", 1, "subgroup_results", "original"),
    ("Additional sites", 1, "subgroup_results", "additional"),
    (
        "At trusts absent from the earlier benchmark",
        2,
        "trusts_absent_from_original_benchmark",
        None,
    ),
]


def plot(summary: Path, output: Path) -> None:
    data = json.loads(summary.read_text())
    style.configure_matplotlib()
    with mpl.rc_context({"savefig.bbox": None}):
        fig, (cohort, error) = plt.subplots(
            1, 2, sharey=True, figsize=(6.7, 3.1), gridspec_kw={"width_ratios": [1.12, 1]}
        )
        fig.subplots_adjust(left=0.025, right=0.985, bottom=0.16, top=0.84, wspace=0.10)
        cohort.set(xlim=(0, 1), ylim=(-0.5, 3.58))
        cohort.set_axis_off()
        style.style_axis(error, grid="x")
        error.spines["left"].set_visible(False)
        error.spines["bottom"].set_color(MUTED)
        error.tick_params(axis="x", colors=MUTED)
        error.set(xlim=(8, 24), xticks=range(8, 25, 4), yticks=[])
        error.set_xlabel("Site normalized mean absolute error (%)", color=INK)

        for ax, heading in [
            (cohort, "A   Cohort membership"),
            (error, "B   Six-week Chronos-2 error"),
        ]:
            ax.set_title(heading, loc="left", pad=5, color=INK, fontsize=10, weight="bold")

        # The two right angles mark inclusion of sites, never an inference about scores.
        for x, root, children in [(0.016, 3, [2, 1]), (0.105, 1, [0])]:
            cohort.plot([x, x], [root - 0.33, children[-1]], color="#849298", lw=0.9)
            for y in children:
                cohort.plot([x, x + 0.057], [y, y], color="#849298", lw=0.9)

        for y, (label, depth, key, subgroup) in zip(range(3, -1, -1), GROUPS, strict=True):
            (row,) = (
                row
                for row in data[key]
                if row["scope"] == "all"
                and row["method"] == "chronos_6w"
                and row["metric"] == "site_nmae_pct"
                and row["route"] == "site"
                and row.get("subgroup") == subgroup
            )
            x = 0.089 * depth
            cohort.text(x, y + 0.045, label, fontsize=8.5, color=INK, va="bottom")
            cohort.text(
                x,
                y - 0.04,
                f"{row['units']} sites  ·  {row['trusts']} trusts",
                fontsize=7.5,
                color=MUTED,
                va="top",
            )

            lo, point, hi = row["lo"], row["estimate"], row["hi"]
            error.hlines(y, lo, hi, color=CHRONOS, lw=1.4)
            error.vlines([lo, hi], y - 0.055, y + 0.055, color=CHRONOS, lw=1)
            error.plot(point, y, marker="o", ms=4.8, color=CHRONOS)
            error.annotate(
                f"{point:.2f}",
                (point, y),
                xytext=(0, 5.5),
                textcoords="offset points",
                ha="center",
                color=CHRONOS,
                fontsize=8,
            )

        output.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(output, metadata={"Title": "Cohort membership and six-week Chronos-2 error"})
        plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--summary", type=Path, default=ROOT / "results/experiments/trust_transfer/summary.json"
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=ROOT / "results/papers/trust_transfer/figures/cohort_transfer.pdf",
    )
    args = parser.parse_args()
    plot(args.summary, args.output)
