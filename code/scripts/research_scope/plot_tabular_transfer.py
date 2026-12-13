"""Paired differences from Chronos-2 across local-history windows."""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from sense_energy.config import REPORTS_DIR

OUT = REPORTS_DIR / "tabular_transfer"


def run():
    pairs = (
        pd.read_csv(OUT / "paired.csv")
        .query("scope == 'all'")
        .set_index(["metric", "method", "reference"])
    )
    fig, axes = plt.subplots(2, 2, figsize=(9, 6.3))
    metrics = [
        ("site_nmae_pct", "Site import error", "Percentage points"),
        ("peak_nmae_pct", "Trust peak size error", "Percentage points"),
        ("timing_mae_hours", "Trust peak timing error", "Hours"),
        ("battery_captured_pct", "Attainable battery peak cut captured", "Percentage points"),
    ]
    methods = [
        ("causilo", "Causilo 1.5 Light", "#067673", "o", -0.22),
        ("kumo", "Kumo Tabular Small", "#ad512f", "s", 0.22),
    ]
    for ax, (metric, title, unit) in zip(axes.flat, metrics, strict=True):
        for key, name, color, marker, shift in methods:
            for weeks in (2, 6, 12):
                primary, rival = f"chronos2_{weeks}w", f"{key}_{weeks}w"
                lhs, rhs = sorted((primary, rival))
                r = pairs.loc[(metric, lhs, rhs)]
                sign = 1 if lhs == rival else -1
                value = sign * r.difference
                lo, hi = sorted((sign * r.lo, sign * r.hi))
                ax.errorbar(
                    weeks + shift,
                    value,
                    yerr=[[value - lo], [hi - value]],
                    color=color,
                    fmt=marker,
                    capsize=3,
                    label=name if weeks == 2 else None,
                )
        ax.axhline(0, lw=1, color="#354650", ls="--")
        ax.set(
            xticks=[2, 6, 12], xlim=(0.8, 13.2), xlabel="Weeks of local meter history", ylabel=unit
        )
        ax.set_title(title, loc="left", fontsize=11, weight="bold")
        ax.spines[["right", "top"]].set_visible(False)
    fig.suptitle(
        "How do tabular forecasts compare with Chronos-2?",
        fontsize=16,
        weight="bold",
        x=0.08,
        ha="left",
    )
    fig.legend(
        *axes.flat[0].get_legend_handles_labels(),
        loc="upper left",
        bbox_to_anchor=(0.07, 0.93),
        ncol=2,
        frameon=False,
    )
    fig.subplots_adjust(left=0.09, right=0.98, bottom=0.13, top=0.81, hspace=0.67, wspace=0.31)
    fig.text(
        0.08,
        0.025,
        "Differences are comparator minus Chronos-2. Whiskers show paired 95% intervals from resampling whole trusts.",
        fontsize=9,
    )
    figures = REPORTS_DIR / "figures" / "trust_transfer"
    figures.mkdir(parents=True, exist_ok=True)
    fig.savefig(figures / "tabular_transfer.pdf")
    fig.savefig(figures / "tabular_transfer.png", dpi=200)
    plt.close(fig)


if __name__ == "__main__":
    run()
