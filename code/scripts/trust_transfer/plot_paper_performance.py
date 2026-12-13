"""Render the two paper figures from aggregate JSON, without private meter records.

From the repository root, run
    python code/scripts/trust_transfer/plot_paper_performance.py
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt

from sense_energy.visualization.style import TRANSFER_METHODS

ROOT = Path(__file__).resolve().parents[3]
WEEKS = (2, 6, 12)
SIZE = (6.65, 3.15)
INK = "#202629"
MUTED = "#50595C"
GRID = "#DADEE0"


def panel_title(ax, letter, title):
    ax.set_title(f"{letter}   {title}", loc="left", fontsize=10.2, fontweight="bold", pad=11)


def format_axis(ax, grid_axis="y"):
    ax.set_axisbelow(True)
    ax.grid(axis=grid_axis, color=GRID, linewidth=0.55)
    ax.spines[["right", "top"]].set_visible(False)
    ax.tick_params(length=2.5, width=0.65, color=MUTED)


def decision_value(records, output):
    fig, (policy, gain) = plt.subplots(1, 2, figsize=SIZE)
    fig.subplots_adjust(left=0.095, right=0.982, bottom=0.25, top=0.855, wspace=0.43)
    records = sorted(records, key=lambda r: r["history_weeks"])
    if tuple(r["history_weeks"] for r in records) != WEEKS:
        raise ValueError("Expected one matched historical policy result per history budget")
    _, blue, circle, _ = TRANSFER_METHODS["chronos"]
    _, sky, tri, _ = TRANSFER_METHODS["chronos_ifs"]
    _, grey, diamond, _ = TRANSFER_METHODS["profile"]
    has_ifs = "chronos_ifs_capture_pct" in records[0]

    panel_title(policy, "A", "Battery policy")
    series = []
    if has_ifs:
        series.append(("chronos_ifs_capture_pct", "Chronos-2 + IFS (prob.)", sky, tri, "-"))
    series.extend(
        [
            ("chronos_capture_pct", "Chronos-2 (median)", blue, circle, "-"),
            ("historical_capture_pct", "Historical threshold", grey, diamond, "--"),
        ]
    )
    for field, label, color, marker, line in series:
        policy.plot(
            WEEKS,
            [row[field] for row in records],
            label=label,
            color=color,
            marker=marker,
            linestyle=line,
            markersize=4.9,
            linewidth=1.65,
        )
    policy.set(xlim=(1.1, 12.9), xticks=WEEKS, ylim=(28, 60), yticks=[30, 35, 40, 45, 50, 55, 60])
    policy.set_xlabel("Available history (weeks)")
    policy.set_ylabel("Attainable peak cut captured (%)")
    policy.legend(
        loc="upper left",
        bbox_to_anchor=(0.0, -0.27),
        borderaxespad=0,
        ncol=2,
        frameon=False,
        handlelength=1.7,
        columnspacing=1.2,
    )
    format_axis(policy)

    panel_title(gain, "B", "Forecast policy gain vs historical")
    for y, row in zip((2, 1, 0), records, strict=True):
        low, high = row["trust_bootstrap_95_pp"]
        point = row["difference_pp_chronos_minus_historical"]
        y_base = y - 0.14 if has_ifs else y
        gain.hlines(y_base, low, high, color=blue, linewidth=1.5)
        gain.vlines([low, high], y_base - 0.06, y_base + 0.06, color=blue, linewidth=1.0)
        gain.plot(point, y_base, color=blue, marker=circle, markersize=4.8)
        if has_ifs:
            lo_i, hi_i = row["chronos_ifs_trust_bootstrap_95_pp"]
            pt_i = row["difference_pp_chronos_ifs_minus_historical"]
            y_ifs = y + 0.14
            gain.hlines(y_ifs, lo_i, hi_i, color=sky, linewidth=1.6)
            gain.vlines([lo_i, hi_i], y_ifs - 0.06, y_ifs + 0.06, color=sky, linewidth=1.0)
            gain.plot(pt_i, y_ifs, color=sky, marker=tri, markersize=5.0)
            gain.annotate(
                f"+{pt_i:.1f} [{lo_i:.1f}, {hi_i:.1f}]",
                (pt_i, y_ifs),
                xytext=(0, 5),
                textcoords="offset points",
                ha="center",
                fontsize=7.3,
            )
        else:
            gain.annotate(
                f"+{point:.1f}  [{low:.1f}, {high:.1f}]",
                (point, y),
                xytext=(0, 8),
                textcoords="offset points",
                ha="center",
                fontsize=8,
            )
    gain.axvline(0, color=MUTED, linewidth=0.85)
    gain.set(xlim=(-0.4, 24.5), xticks=[0, 5, 10, 15, 20], ylim=(-0.55, 2.75))
    gain.set_yticks([2, 1, 0], ["2 weeks", "6 weeks", "12 weeks"])
    gain.set_xlabel("Difference in capture (percentage points)")
    format_axis(gain, "x")
    gain.spines["left"].set_visible(False)
    gain.tick_params(axis="y", length=0)
    fig.text(
        0.975,
        0.037,
        "Whiskers show 95% trust-bootstrap intervals.",
        ha="right",
        fontsize=7.9,
        color=MUTED,
    )
    fig.savefig(output, metadata={"Title": "Battery policy performance and paired gain"})
    plt.close(fig)


def history_peaks(summary, output):
    records = {
        (r["metric"], r["method"], r["route"]): r
        for r in summary["heldout_results"]
        if r["scope"] == "all" and r["split"] == "test"
    }
    fig, axes = plt.subplots(1, 3, figsize=SIZE, gridspec_kw={"width_ratios": [1.58, 1, 1]})
    fig.subplots_adjust(left=0.09, right=0.975, bottom=0.28, top=0.855, wspace=0.55)
    site = axes[0]
    panel_title(site, "A", "Site demand")
    has_ifs = ("site_nmae_pct", "chronos_ifs_6w", "site") in records
    has_copula = ("peak_nmae_pct", "chronos_ifs_copula_6w", "direct") in records
    families = [
        ("profile", "Profile", "--", 0),
        ("pooled_gbm", "LightGBM", "-.", 0),
        ("chronos", "Chronos-2", "-", 4 if has_ifs else 0),
    ]
    if has_ifs:
        families.append(("chronos_ifs", "Chronos-2 + IFS", "--", -5))
    for family, label, line, dy in families:
        _, color, marker, _ = TRANSFER_METHODS[family]
        values = [records["site_nmae_pct", f"{family}_{w}w", "site"]["estimate"] for w in WEEKS]
        site.plot(WEEKS, values, marker=marker, color=color, linestyle=line, linewidth=1.5)
        site.annotate(
            label,
            (12, values[-1]),
            xytext=(4, dy),
            textcoords="offset points",
            va="center",
            fontsize=7.3,
            color=INK,
        )
    site.set(xlim=(1, 19.5), xticks=WEEKS, ylim=(11, 23.3), yticks=[12, 15, 18, 21])
    site.set_ylabel("Normalized MAE (%)")
    site.set_xlabel("Available history (weeks)")
    format_axis(site)

    peak_arms = [("chronos", "chronos_6w", "bottom_up", "Sum")]
    if has_copula:
        peak_arms.append(("chronos_ifs", "chronos_ifs_copula_6w", "direct", "Copula"))
    peak_arms.append(("direct_peak", "direct_peak_6w", "direct", "Direct"))

    for ax, letter, title, metric, ylabel, limits, ticks, decimals in (
        (
            axes[1],
            "B",
            "Trust peak size",
            "peak_nmae_pct",
            "Normalized MAE (%)",
            (7.5, 21),
            [8, 12, 16, 20],
            1,
        ),
        (
            axes[2],
            "C",
            "Peak timing",
            "timing_mae_hours",
            "Timing MAE (h)",
            (1.5, 2.65),
            [1.5, 1.8, 2.1, 2.4],
            2,
        ),
    ):
        panel_title(ax, letter, title)
        for x, (family, method_key, route, _) in enumerate(peak_arms):
            row = records[metric, method_key, route]
            value, low, high = (row[key] for key in ("estimate", "lo", "hi"))
            _, color, marker, _ = TRANSFER_METHODS[family]
            ax.vlines(x, low, high, color=color, linewidth=1.5)
            ax.hlines([low, high], x - 0.085, x + 0.085, color=color, linewidth=1)
            ax.plot(x, value, marker=marker, color=color, markersize=5.0)
            ax.annotate(
                f"{value:.{decimals}f}",
                (x, value),
                xytext=(5, 0),
                textcoords="offset points",
                va="center",
                fontsize=7.5,
            )
        ax.set(xlim=(-0.45, len(peak_arms) - 0.25), ylim=limits, yticks=ticks, ylabel=ylabel)
        ax.set_xticks(range(len(peak_arms)), [a[3] for a in peak_arms])
        ax.tick_params(axis="x", pad=5)
        format_axis(ax)
    fig.text(
        0.09,
        0.075,
        "Peak panels use six weeks of history. Site sum aggregates Chronos-2 forecasts.",
        color=MUTED,
        fontsize=8,
    )
    fig.text(
        0.09, 0.028, "Whiskers show 95% intervals from resampling trusts.", color=MUTED, fontsize=8
    )
    fig.savefig(output, metadata={"Title": "Site demand error and trust peak forecasts"})
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--results-dir", type=Path, default=ROOT / "results/experiments/trust_transfer"
    )
    parser.add_argument(
        "--output-dir", type=Path, default=ROOT / "results/papers/trust_transfer/figures"
    )
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    with mpl.rc_context(
        {
            "font.family": "DejaVu Sans",
            "font.size": 8.4,
            "text.color": INK,
            "axes.labelcolor": INK,
            "axes.edgecolor": MUTED,
            "axes.linewidth": 0.65,
            "xtick.color": INK,
            "ytick.color": INK,
            "axes.labelsize": 8.4,
            "axes.labelpad": 5,
            "xtick.labelsize": 7.9,
            "ytick.labelsize": 7.9,
            "legend.fontsize": 8.1,
            "lines.markersize": 4.8,
            "pdf.fonttype": 42,
            "savefig.facecolor": "white",
        }
    ):
        decision_value(
            json.loads((args.results_dir / "historical_battery_ceiling.json").read_text()),
            args.output_dir / "decision_value.pdf",
        )
        history_peaks(
            json.loads((args.results_dir / "summary.json").read_text()),
            args.output_dir / "history_peaks.pdf",
        )


if __name__ == "__main__":
    main()
