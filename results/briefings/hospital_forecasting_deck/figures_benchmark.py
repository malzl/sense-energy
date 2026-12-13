"""Draw five-lead forecast scores on the same held-out site readings."""

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import Rectangle

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
STUDY = ROOT / "results/experiments/hospital_forecast/main"
sys.path.insert(0, str(ROOT / "code/scripts/deck"))
import _deck as style  # noqa: E402

LEADS = [1, 2, 3, 7, 14]
MODELS = {
    "last_reading": "Last reading",
    "climatology": "Site climatology",
    "weekly_persistence": "Weekly persistence",
    "weekly_analog": "12-week weekday median",
    "seasonal_ema": "Seasonal exponential average",
    "seasonal_sarima": "SARIMA",
    "lear": "LEAR model, four windows",
    "lgb_q_load": "Tree-based model, meter only",
    "lgb_q_calendar": "Tree-based model, meter + calendar",
    "chronos2_c8192": "Chronos-2, full history",
    "chronos3_c32768": "Chronos-3 Base, full history",
    "t0gamma_all_history": "T0-gamma, all available history",
    "timestral_c32768": "Timestral, full history",
    "fixed_pair": "Mean of Chronos-2 and tree-based model",
    "large_c672": "Chronos-3 Large, 14 days of history",
    "large_c32768": "Chronos-3 Large, full history",
}


def benchmark_scores(leads=LEADS):
    all_scores = pd.read_csv(STUDY / "classic_benchmark/proper_scores/scores.csv")
    scores = all_scores.loc[all_scores.model.isin(MODELS) & all_scores.lead.isin(leads)]
    if not (scores.rows.eq(239703) & scores.sites.eq(77) & scores.dates.eq(69)).all():
        raise ValueError("The forecast tests use different site readings")
    counts = scores.groupby(["lead", "model"]).size()
    if len(counts) != len(leads) * len(MODELS) or not counts.eq(1).all():
        raise ValueError("Missing or repeated model and lead in the benchmark")
    return scores


def main():
    scores = benchmark_scores()
    leads = LEADS
    table = scores.pivot(index="model", columns="lead", values="site_ncrps").loc[
        list(MODELS), leads
    ]
    if not np.isfinite(table.values).all():
        raise ValueError("Missing benchmark score")

    style.setup()
    fig = plt.figure(figsize=(145.6 * style.MM, 53 * style.MM))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set(xlim=(0, 1), ylim=(0, 1))
    ax.axis("off")

    # Each cell uses the same zero and maximum. Bold the lowest displayed value per lead.
    cell_start = 0.35
    cell_width = 0.130
    max_bar_width = 0.069
    scale = np.ceil(table.max().max() / 10) * 10
    row_height = 0.0545
    first_y = 0.895
    ax.text(0.004, 0.975, "Site-scaled CRPS (%)", va="center", weight="bold", fontsize=7.1)
    for ci, lead in enumerate(leads):
        x = cell_start + ci * cell_width
        ax.text(x, 0.975, f"{lead} day" + ("s" if lead > 1 else ""), va="center", weight="bold")
    ax.plot([0.004, 0.987], [0.929, 0.929], color=style.ASH, lw=0.55)
    for ri, (key, values) in enumerate(table.iterrows()):
        y = first_y - ri * row_height
        if ri in [3, 9, 13, 14]:
            ax.plot([0.004, 0.987], [y + row_height / 2] * 2, color=style.STONE, lw=0.35)
        ax.text(0.004, y, MODELS[key], va="center", fontsize=6.7)
        for ci, (lead, value) in enumerate(values.items()):
            x = cell_start + ci * cell_width
            best = round(value, 1) == round(table[lead].min(), 1)
            ax.add_patch(
                Rectangle(
                    (x, y - 0.014),
                    max_bar_width * value / scale,
                    0.028,
                    facecolor=style.TEXT_TEAL if best else style.LIGHT_BLUE,
                    edgecolor="none",
                )
            )
            ax.text(
                x + 0.112,
                y,
                f"{value:.1f}",
                va="center",
                ha="right",
                color=style.TEXT_TEAL if best else style.CHARCOAL,
                weight="bold" if best else "normal",
                fontsize=6.7,
            )
    ax.text(
        0.004,
        0.005,
        "Shorter bars show lower scores. Bold values show the lowest score at each lead, to one decimal place.",
        va="bottom",
        fontsize=6.1,
        color=style.ASH,
    )
    output = HERE / "figures" / "benchmark.pdf"
    output.parent.mkdir(exist_ok=True)
    fig.savefig(
        output, metadata={"Title": "Hospital forecast scores by lead", "CreationDate": None}
    )
    plt.close(fig)


if __name__ == "__main__":
    main()
