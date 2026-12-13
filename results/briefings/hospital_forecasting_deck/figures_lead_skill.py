"""Compare probabilistic forecast scores by lead on the common hospital test cases."""

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from figures_benchmark import LEADS, benchmark_scores

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT / "code/scripts/deck"))
import _deck as style  # noqa: E402

MODELS = {
    "climatology": ("Site climatology", style.ASH, (0, (3, 2)), "x"),
    "weekly_persistence": ("Weekly persistence", style.CHARCOAL, "-", "o"),
    "seasonal_ema": ("Seasonal average", style.TEXT_ORANGE, "-", "^"),
    "lgb_q_calendar": ("Tree-based model", style.TEXT_TEAL, "-", "s"),
    "lear": ("LEAR model", style.PURPLE, "-", "D"),
    "t0gamma_all_history": ("T0-gamma", style.PURPLE, (0, (3, 1.5)), "^"),
    "timestral_c32768": ("Timestral", style.BLUE, "-", "o"),
    "large_c32768": ("Chronos-3 Large, full history", style.TEXT_ORANGE, "-", "s"),
    "fixed_pair": ("Mean of tree-based and Chronos-2", style.CHARCOAL, "-", "D"),
}


def main():
    scores = benchmark_scores()
    values = scores.pivot(index="lead", columns="model", values="site_ncrps").loc[LEADS]
    assert values[list(MODELS)].notna().all().all()
    style.setup()
    fig = plt.figure(figsize=(145.6 * style.MM, 53 * style.MM))
    for left, heading, names, limits, ticks in [
        (
            0.080,
            "Simple rules, LEAR model and tree-based model",
            ["climatology", "weekly_persistence", "seasonal_ema", "lear", "lgb_q_calendar"],
            (8, 21),
            [8, 12, 16, 20],
        ),
        (
            0.570,
            "Closer view of the models with lower scores",
            ["timestral_c32768", "t0gamma_all_history", "fixed_pair", "large_c32768"],
            (8, 16.15),
            [8, 10, 12, 14, 16],
        ),
    ]:
        ax = fig.add_axes([left, 0.385, 0.395, 0.505])
        for name in names:
            label, colour, line, marker = MODELS[name]
            ax.plot(
                LEADS,
                values[name],
                color=colour,
                ls=line,
                marker=marker,
                ms=2.8,
                lw=1.1,
                label=label,
            )
        ax.grid(axis="y")
        ax.set(
            xlim=(0.6, 14.4),
            xticks=LEADS,
            xlabel="Days ahead",
            ylim=limits,
            yticks=ticks,
            ylabel="Site-scaled CRPS (%)",
        )
        ax.set_title(heading, loc="left", fontsize=6.9, weight="bold", pad=4)
        handles, labels = ax.get_legend_handles_labels()
        fig.legend(
            handles,
            labels,
            loc="lower center",
            ncol=2,
            bbox_to_anchor=(left + 0.184, -0.01),
            fontsize=6.0,
            columnspacing=1.25,
            handlelength=1.4,
            labelspacing=0.3,
        )
    fig.savefig(
        HERE / "figures/lead_scores.pdf",
        metadata={
            "Title": "Forecast score by lead time on the same NHS half-hours",
            "CreationDate": None,
        },
    )
    plt.close(fig)


if __name__ == "__main__":
    main()
