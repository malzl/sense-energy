"""Paired effects of visitor-origin weather and lagged traffic on daily forecast error."""

import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from sense_energy.config import REPORTS_DIR


def dot(ax, row, column, interval, position, color, marker, label=None):
    value = row[column]
    lo, hi = row[interval]
    ax.errorbar(
        value,
        position,
        xerr=[[value - lo], [hi - value]],
        color=color,
        fmt=marker,
        capsize=2.5,
        label=label,
    )


def run(destination=None):
    out = REPORTS_DIR / "foundation_comparison"
    destination = destination or out
    fig, axes = plt.subplots(1, 2, figsize=(9.4, 2.9), layout="constrained")
    colors = {"timestral": "#b04b20", "t0gamma": "#006e73"}
    for family, color in colors.items():
        origin = out / f"{family}_visitor_origins.json"
        if not origin.exists():
            continue
        result = json.loads(origin.read_text())["daily"]["contrasts"]
        label = "Timestral" if family == "timestral" else "T0-gamma"
        marker = "s" if family == "t0gamma" else "^"
        shift = 0.09 if family == "timestral" else -0.09

        for y, contrast in enumerate(
            (
                "mobility_minus_site_weather",
                "mobility_minus_uniform",
                "uniform_and_mobility_minus_uniform",
            )
        ):
            dot(
                axes[0],
                result[contrast],
                "nmae_pp",
                "paired_date_block_95_pp",
                y + shift,
                color,
                marker,
                label if y == 0 else None,
            )
        for y, w in enumerate(("none", "ifs")):
            path = out / f"traffic_{family}_{w}.json"
            if path.exists():
                flow = json.loads(path.read_text())["webtris"]["paired_contrasts"]
                dot(
                    axes[1],
                    flow["direct_past_minus_archived"],
                    "difference_pp",
                    "ci95_pp",
                    y + shift,
                    color,
                    marker,
                )
    for ax, title, labels in [
        (
            axes[0],
            "Visitor-origin weather",
            [
                "Visit weights vs site only",
                "Visit weights vs equal weights",
                "Add visit weights to equal weights",
            ],
        ),
        (axes[1], "Historical road flow", ["History-only forecast", "IFS forecast"]),
    ]:
        ax.axvline(0, lw=0.8, color=".45")
        ax.set(
            yticks=range(len(labels)),
            yticklabels=labels,
            title=title,
            xlabel="Change in daily import error (percentage points)",
        )
        ax.set_ylim(len(labels) - 0.55, -0.55)
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="x", alpha=0.16)
        ax.tick_params(labelsize=8)
        ax.xaxis.label.set_size(8)
        ax.title.set_fontsize(11)
    axes[0].legend(loc="lower left", bbox_to_anchor=(0, 1.07), ncol=2, frameon=False, fontsize=8)
    fig.savefig(destination / "activity_models.pdf")
    fig.savefig(destination / "activity_models.png", dpi=200)
    plt.close(fig)


if __name__ == "__main__":
    run()
