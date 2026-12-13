"""Publication figure for the paired whole-trust foundation-model comparison."""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from sense_energy.config import REPORTS_DIR


def run():
    out = REPORTS_DIR / "foundation_comparison"
    scores = pd.read_csv(out / "transfer_summary.csv").query("scope == 'all'")
    pairs = pd.read_csv(out / "transfer_paired.csv").query("scope == 'all'")
    methods = {
        "chronos": ("Chronos-2", "#575c66", "o"),
        "t0gamma": ("T0-gamma", "#006e73", "s"),
        "timestral": ("Timestral", "#b04b20", "^"),
    }
    fig, axes = plt.subplots(2, 3, figsize=(11, 6.4), layout="constrained")
    for ax, (metric, title) in zip(
        axes.flat[:4],
        [
            ("site_nmae_pct", "Site import error (%)"),
            ("peak_nmae_pct", "Trust peak size error (%)"),
            ("timing_mae_hours", "Trust peak timing error (hours)"),
            ("battery_captured_pct", "Attainable battery peak cut captured (%)"),
        ],
        strict=True,
    ):
        for model, (label, color, marker) in methods.items():
            x = [2, 6, 12]
            y = [
                scores.loc[
                    (scores.metric == metric) & (scores.method == f"{model}_{w}w"), "estimate"
                ].item()
                for w in x
            ]
            ax.plot(x, y, marker=marker, color=color, label=label, lw=1.8)
        ax.set(xticks=x, xlabel="Local history (weeks)", title=title)
    for ax, (metric, title) in zip(
        axes.flat[4:],
        [
            ("site_nmae_pct", "Site error difference from Chronos-2 (pp)"),
            ("battery_captured_pct", "Battery capture difference from Chronos-2 (pp)"),
        ],
        strict=True,
    ):
        ax.axhline(0, color="0.4", lw=0.75)
        for idx, (model, (_, color, marker)) in enumerate(list(methods.items())[1:]):
            for w in (2, 6, 12):
                r = pairs[
                    (pairs.metric == metric)
                    & (pairs.method == f"chronos_{w}w")
                    & (pairs.reference == f"{model}_{w}w")
                ].iloc[0]
                ax.errorbar(
                    w + (-0.2 if idx == 0 else 0.2),
                    -r.difference,
                    yerr=[[r.hi - r.difference], [r.difference - r.lo]],
                    fmt=marker,
                    color=color,
                    capsize=3,
                    ms=5,
                )
        ax.set(xticks=[2, 6, 12], xlabel="Local history (weeks)", title=title)
    for ax in axes.flat:
        ax.spines[["right", "top"]].set_visible(False)
        ax.grid(axis="y", alpha=0.2)
        ax.title.set_fontsize(10)
    axes.flat[0].legend(frameon=False, fontsize=8)
    fig.savefig(out / "transfer_models.png", dpi=220)
    fig.savefig(out / "transfer_models.pdf")
    plt.close(fig)


if __name__ == "__main__":
    run()
