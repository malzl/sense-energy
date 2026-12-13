"""Plot matched collisions and half-hourly forecast errors from the aggregate results."""

import argparse
import json
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.transforms import blended_transform_factory

from sense_energy.config import REPORTS_DIR
from sense_energy.visualization import style

COMPARISONS = (
    ("within_1km_final", "Within 1 km"),
    ("within_500m_final", "Within 500 m"),
    ("serious_fatal_within_1km_final", "Serious or fatal, within 1 km"),
    ("within_1km_weather_matched_final", "Weather matched, within 1 km"),
    ("ring_3_to_5km_final", "3–5 km from site"),
)
INK = "#232C31"
MUTED = "#4F6069"
BLUE = "#006894"


def signed(value):
    return f"{value:+.2f}".replace("-", "−")


def plot(report, directory):
    results = json.loads(report.read_text())["results"]
    style.configure_matplotlib()
    with mpl.rc_context({"savefig.bbox": None, "pdf.fonttype": 42}):
        fig, axes = plt.subplots(
            1, 3, figsize=(7.25, 3.35), gridspec_kw={"width_ratios": [2.05, 1.9, 1.15]}
        )
        fig.subplots_adjust(left=0.032, right=0.985, top=0.715, bottom=0.25, wspace=0.075)
        labels, forest, values = axes
        for a in axes:
            a.set_ylim(-0.5, 4.5)
            a.set_yticks([])
        labels.axis("off")
        values.axis("off")
        forest.set_xlim(-2.05, 2.05)
        forest.set_xticks([-2, -1, 0, 1, 2])
        forest.spines[["left", "top", "right"]].set_visible(False)
        forest.spines["bottom"].set_color(MUTED)
        forest.tick_params(axis="x", labelsize=8, color=MUTED, length=3)
        forest.axvline(0, color="#70818B", linewidth=1)
        forest.set_xlabel("Difference (percentage points)", fontsize=8.5, labelpad=5, color=INK)
        label_coords = blended_transform_factory(labels.transAxes, labels.transData)
        value_coords = blended_transform_factory(values.transAxes, values.transData)
        labels.text(
            0,
            1.06,
            "Collision comparison",
            transform=labels.transAxes,
            weight="bold",
            fontsize=8.6,
            color=INK,
        )
        labels.text(
            0.99,
            1.06,
            "Events",
            ha="right",
            transform=labels.transAxes,
            weight="bold",
            fontsize=8.6,
            color=INK,
        )
        values.text(
            0,
            1.06,
            "Difference [95% CI]",
            transform=values.transAxes,
            weight="bold",
            fontsize=8.6,
            color=INK,
        )
        for i, (key, label) in enumerate(COMPARISONS):
            row = results[key]
            estimate = row["contrasts"]["post_abs"]
            point = estimate["estimate"]
            lo, hi = estimate["date_block_95"]
            if not (forest.get_xlim()[0] <= lo <= point <= hi <= forest.get_xlim()[1]):
                raise ValueError(f"Check plotting limits for {key}")
            y = 4 - i
            primary = i == 0
            color = BLUE if primary else MUTED
            weight = "bold" if primary else "normal"
            labels.text(
                0,
                y,
                label,
                transform=label_coords,
                va="center",
                fontsize=8.6,
                color=INK,
                weight=weight,
            )
            labels.text(
                0.99,
                y,
                f"{row['events']:,}",
                transform=label_coords,
                ha="right",
                va="center",
                color=INK,
                fontsize=8.6,
                weight=weight,
            )
            forest.hlines(y, lo, hi, color=color, linewidth=1.65)
            forest.vlines([lo, hi], y - 0.1, y + 0.1, color=color, linewidth=1.1)
            forest.plot(
                point, y, "D" if primary else "o", color=color, markersize=5.1 if primary else 4.7
            )
            values.text(
                0,
                y,
                f"{signed(point)}  [{signed(lo)}, {signed(hi)}]",
                transform=value_coords,
                va="center",
                color=color,
                fontsize=8.4,
                weight=weight,
            )
        fig.text(
            0.032,
            0.945,
            "Forecast error following a nearby road collision",
            fontsize=13.2,
            weight="bold",
            color=INK,
        )
        fig.text(
            0.032,
            0.861,
            "Four complete half-hours after each collision, compared with matched days at the same site.",
            fontsize=9.1,
            color=MUTED,
        )
        fig.text(
            0.032,
            0.049,
            "Absolute error is scaled by mean site import. Negative values indicate smaller errors after collisions.",
            fontsize=8.2,
            color=MUTED,
        )
        directory.mkdir(parents=True, exist_ok=True)
        name = directory / "traffic_collision_error"
        fig.savefig(
            name.with_suffix(".pdf"),
            metadata={"Title": "Forecast error following a nearby road collision"},
        )
        fig.savefig(name.with_suffix(".png"), dpi=300)
        plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--report", type=Path, default=REPORTS_DIR / "traffic_forecasts/collision_associations.json"
    )
    parser.add_argument(
        "--output-dir", type=Path, default=REPORTS_DIR / "figures/traffic_forecasts"
    )
    args = parser.parse_args()
    plot(args.report, args.output_dir)
