"""Show the paired input comparison on a common forecast panel at one and two days."""

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from figures_mobility import ATTRIBUTION

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
SOURCE = ROOT / "results/experiments/hospital_forecast/mobility/input_ladder"
sys.path.insert(0, str(ROOT / "code/scripts/deck"))
import _deck as style  # noqa: E402

MODELS = [
    ("Meter readings", "load", None),
    ("Meter + calendar", "calendar", "load"),
    ("Meter + calendar + weather", "weather", "calendar"),
    ("Weather model + visits", "weather_visits", "weather"),
    ("Weather model + traffic", "weather_roads", "weather"),
    ("Weather model + both", "weather_visits_roads", "weather"),
]


def main():
    scores = (
        pd.read_csv(SOURCE / "scores.csv").query("sample == 'all'").set_index(["lead", "model"])
    )
    delta = (
        pd.read_csv(SOURCE / "paired.csv")
        .query("sample == 'all' and metric == 'site_ncrps'")
        .set_index(["lead", "model", "reference"])
    )
    assert scores.rows.eq(86632).all() and scores.sites.eq(31).all()
    style.setup()
    fig = plt.figure(figsize=(145.6 * style.MM, 53 * style.MM))
    data_bottom, data_height = 0.19, 0.59
    table = fig.add_axes([0.0, data_bottom, 0.66, data_height])
    forest = fig.add_axes([0.735, data_bottom, 0.255, data_height])
    for ax in (table, forest):
        ax.set_ylim(5.5, -0.5)
        ax.axhline(2.5, linewidth=0.45, color=style.STONE)

    fig.text(0.005, 0.96, "Model inputs", fontweight="bold", va="top")
    fig.text(0.385, 0.96, "Scaled CRPS (%)", ha="center", fontweight="bold", va="top")
    fig.text(0.581, 0.96, "80% interval coverage (%)", ha="center", fontweight="bold", va="top")
    fig.text(0.858, 0.96, "Change in scaled CRPS", ha="center", fontweight="bold", va="top")
    for x, label in ((0.341, "1 day"), (0.429, "2 days"), (0.537, "1 day"), (0.625, "2 days")):
        fig.text(x, 0.839, label, ha="center", va="center", color=style.ASH, fontsize=6.2)
    for x, label, color, marker in (
        (0.77, "1 day", style.BLUE, "o"),
        (0.874, "2 days", style.TEXT_ORANGE, "s"),
    ):
        forest.plot(
            x,
            0.839,
            marker=marker,
            markersize=3.1,
            transform=fig.transFigure,
            color=color,
            clip_on=False,
        )
        fig.text(x + 0.013, 0.839, label, va="center", fontsize=6.2)
    table.axis("off")
    table.set_xlim(0, 0.66)
    for row, (label, model, reference) in enumerate(MODELS):
        table.text(0.005, row, label, va="center", fontsize=6.6)
        for lead, err_x, cov_x, offset, color, marker in (
            (1, 0.341, 0.537, -0.15, style.BLUE, "o"),
            (2, 0.429, 0.625, 0.15, style.TEXT_ORANGE, "s"),
        ):
            value = scores.loc[(lead, model)]
            table.text(err_x, row, f"{value.site_ncrps:.2f}", ha="center", va="center")
            table.text(cov_x, row, f"{value.coverage80:.1f}", ha="center", va="center")
            if reference is not None:
                diff = delta.loc[(lead, model, reference)]
                forest.plot(
                    [diff.lo, diff.hi],
                    [row + offset] * 2,
                    color=color,
                    linewidth=1.0,
                    solid_capstyle="round",
                )
                forest.plot(diff.change, row + offset, marker=marker, color=color, markersize=3)
    forest.axvline(0, linewidth=0.65, linestyle=(0, (2, 2)), color=style.ASH, zorder=0)
    forest.set(
        xlim=(-0.91, 0.20),
        xticks=[-0.8, -0.4, 0],
        yticks=[],
        xlabel="Percentage points",
    )
    forest.spines["left"].set_visible(False)
    fig.text(
        0.005,
        0.084,
        "Each change is relative to the preceding model above the line, and to the weather model below it.\n"
        "Lower scores are better. Bars show paired 95% block bootstrap intervals.",
        color=style.ASH,
        fontsize=6.2,
        va="center",
    )
    output = HERE / "figures" / "inputs.pdf"
    output.parent.mkdir(exist_ok=True)
    fig.savefig(
        output,
        metadata={
            "Title": "Hospital demand forecasts with different input data",
            "Subject": ATTRIBUTION,
            "CreationDate": None,
        },
    )
    plt.close(fig)


if __name__ == "__main__":
    main()
