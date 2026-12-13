"""Plot the paired daily electricity and visitor comparisons from aggregate results."""

import argparse
import json
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.transforms import blended_transform_factory

from sense_energy.config import REPORTS_DIR
from sense_energy.visualization import style

INK = "#20353E"
TEAL = "#126380"
GRAY = "#596970"


def effect_panel(ax, heading, summary, rows, limits, ticks):
    style.style_axis(ax)
    ax.spines["left"].set_visible(False)
    ax.spines["bottom"].set_color(GRAY)
    ax.set(xlim=limits, xticks=ticks, ylim=(-0.55, 3.7), yticks=[])
    ax.tick_params(axis="x", colors=GRAY)
    # Draw the reference only through the mark for each comparison, keeping
    # the row labels on clear white space.
    text_coords = blended_transform_factory(ax.transAxes, ax.transData)
    for y, (label, point, interval, weighted) in zip(range(3, -1, -1), rows, strict=True):
        color = TEAL if weighted else GRAY
        estimate = f"{point:+.3f}".replace("-", "−")
        ax.text(0, y + 0.32, label, transform=text_coords, fontsize=8.1, color=INK, va="center")
        ax.text(
            1,
            y + 0.32,
            estimate,
            transform=text_coords,
            fontsize=8,
            color=color,
            ha="right",
            va="center",
            weight="bold" if weighted else "normal",
        )
        lo, hi = interval
        ax.vlines(0, y - 0.20, y + 0.13, color="#9DAEB6", lw=0.85)
        ax.hlines(y, lo, hi, color=color, lw=1.5)
        ax.vlines([lo, hi], y - 0.065, y + 0.065, color=color, lw=1)
        ax.plot(point, y, "o", color=color, ms=4.5)
    ax.text(0, 1.13, heading, transform=ax.transAxes, fontsize=11, color=INK, weight="bold")
    ax.text(0, 1.035, summary, transform=ax.transAxes, fontsize=8, color=GRAY)
    ax.set_xlabel("Change in normalized MAE (percentage points)", color=INK)


def plot(input_dir: Path, output_dir: Path):
    forecasts = json.loads((input_dir / "forecast.json").read_text())
    visits = json.loads((input_dir / "overlap_footfall.json").read_text())
    if forecasts["attribution"] != visits["attribution"]:
        raise ValueError("Attribution differs between input results")
    electricity = forecasts["scores"]
    e_scores, e_diffs = electricity["equal_site_nmae_pct"], electricity["contrasts"]
    v_scores, v_diffs = visits["equal_destination_nmae_pct"], visits["paired_differences"]
    left = [
        ("Site weather vs calendar and meter lags", "site_weather_minus_calendar_load", False),
        ("Equal-origin weather vs site weather", "uniform_minus_site_weather", False),
        ("Visit-weighted weather vs site weather", "mobility_minus_site_weather", True),
        ("Visit-weighted vs equal-origin weather", "mobility_minus_uniform", True),
    ]
    right = [
        ("Past visits, equal weights vs own history", "equal_lag_minus_own_only", False),
        ("Past visits, overlap vs equal weights", "overlap_lag_minus_equal_lag", True),
        ("Same-day visits, equal weights vs own history", "equal_same_day_minus_own_only", False),
        (
            "Same-day visits, overlap vs equal weights",
            "overlap_same_day_minus_equal_same_day",
            True,
        ),
    ]
    style.configure_matplotlib()
    with mpl.rc_context({"savefig.bbox": None}):
        fig, (a, b) = plt.subplots(1, 2, figsize=(7.4, 3.6))
        fig.subplots_adjust(left=0.027, right=0.979, bottom=0.23, top=0.80, wspace=0.15)
        effect_panel(
            a,
            "A   Hospital electricity import",
            f"Site weather {e_scores['site_weather']:.3f}%  ·  visit-weighted {e_scores['mobility']:.3f}%",
            [
                (label, e_diffs[k]["nmae_pp"], e_diffs[k]["paired_date_block_95_pp"], w)
                for label, k, w in left
            ],
            (-0.48, 0.48),
            [-0.4, -0.2, 0, 0.2, 0.4],
        )
        effect_panel(
            b,
            "B   Daily visits",
            f"Own {v_scores['own_only']:.2f}%  ·  past {v_scores['equal_lag']:.2f}%  ·  same-day {v_scores['equal_same_day']:.2f}%",
            [(label, v_diffs[k]["estimate_pp"], v_diffs[k]["ci95_pp"], w) for label, k, w in right],
            (-4.8, 0.55),
            [-4, -3, -2, -1, 0],
        )
        fig.text(
            0.027,
            0.045,
            "Negative values indicate lower error. Bars show paired 95% intervals from 14-day date blocks. "
            "Same-day visits are retrospective.",
            fontsize=7.4,
            color=GRAY,
        )
        caption = (
            f"Daily import at three hospitals ({electricity['scored_site_days']:,} site-days). The site model uses "
            "calendar, meter lags and local forecast weather. The spatial models add forecasts for the same "
            "supported origins with either equal weights per origin or visit weights. Footfall at four "
            f"venues ({visits['destination_days']} venue-days). Other venues' counts are scaled by training-period "
            "means and given equal or catchment-overlap weights. The footfall subtitle reports equal-donor "
            "scores for the past and same-day comparisons. Catchment weights are estimated for calendar 2024, "
            "which includes the footfall test dates. Errors are normalized within destination and averaged "
            "equally. Each axis uses its own scale. "
            + forecasts["forecast_source"]["credit"]
            + " "
            + visits["attribution"]
        )
        output_dir.mkdir(parents=True, exist_ok=True)
        base = output_dir / "mobility_origin_signal"
        fig.savefig(
            base.with_suffix(".pdf"),
            metadata={"Title": "Visitor origins and daily forecast error", "Subject": caption},
        )
        fig.savefig(
            base.with_suffix(".png"),
            dpi=600,
            metadata={"Title": "Visitor origins and daily forecast error", "Description": caption},
        )
        plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", type=Path, default=REPORTS_DIR / "mobility2")
    parser.add_argument("--output-dir", type=Path, default=REPORTS_DIR / "figures/mobility2")
    args = parser.parse_args()
    plot(args.input_dir, args.output_dir)
