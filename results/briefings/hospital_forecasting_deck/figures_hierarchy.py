"""Verify Large forecasts from individual meters to complete measured trust totals and their
national sum (the trusts complete on each test date)."""

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT / "code/scripts/deck"))
import _deck as style  # noqa: E402

HIERARCHY = ROOT / "results/experiments/hospital_forecast/main/chronos3/large/hierarchy"
DATA = HIERARCHY / "native/scores.csv"
NATIONAL = HIERARCHY / "probabilistic/national/point_scores.csv"
LEVELS = [
    ("meter", "Meters", style.BLUE, "o"),
    ("site", "Sites", style.TEXT_ORANGE, "s"),
    ("trust", "Trusts", style.TEXT_TEAL, "^"),
    ("national", "National", style.TEXT_GOLD, "D"),
]
ROW_Y = 0.545
ROW_STEP = 0.15


def main():
    scores = pd.read_csv(DATA).set_index(["lead", "level", "method"]).sort_index()
    national = pd.read_csv(NATIONAL).set_index(["lead", "method", "metric"]).sort_index()
    leads = [1, 2, 3, 7, 14]
    assert sorted(set(scores.index.get_level_values("lead"))) == leads
    expected_nodes = [79, 71, 12]
    style.setup()
    fig = plt.figure(figsize=(145.6 * style.MM, 53 * style.MM))
    fig.text(0.010, 0.965, "Forecast issued at each level", va="top", weight="bold")
    fig.text(0.484, 0.965, "Day-ahead absolute error and coverage", va="top", weight="bold")
    ax = fig.add_axes([0.081, 0.246, 0.340, 0.565])
    table = fig.add_axes([0.482, 0.20, 0.513, 0.62])
    table.set(xlim=(0, 1), ylim=(0, 1))
    table.axis("off")
    for x, label in [
        (0.01, "Level"),
        (0.32, "Direct"),
        (0.52, "Sum of\nparts"),
        (0.72, "Weekly\nrepeat"),
        (0.98, "80%\ncoverage"),
    ]:
        table.text(x, 0.96, label, ha="left" if x < 0.1 else "right", va="top", fontsize=6.2)
    table.plot([0.01, 0.99], [0.65, 0.65], color=style.STONE, lw=0.5)
    for index, (key, label, color, marker) in enumerate(LEVELS):
        if key == "national":
            assert int(national.loc[(1, "direct", "nmae"), "dates"]) == 69
            curve = [national.loc[(lead, "direct", "ncrps"), "change"] for lead in leads]
            ax.plot(leads, curve, marker=marker, ms=2.8, lw=1.1, color=color, label=label)
            row = [
                (0.01, f"{label} (1)"),
                (0.32, f"{national.loc[(1, 'direct', 'nmae'), 'change']:.1f}"),
                (0.52, f"{national.loc[(1, 'sum_trusts', 'nmae'), 'change']:.1f}"),
                (0.72, f"{national.loc[(1, 'weekly_persistence', 'nmae'), 'change']:.1f}"),
                (0.98, f"{national.loc[(1, 'direct', 'coverage80'), 'change']:.1f}%"),
            ]
            for x, value in row:
                table.text(
                    x,
                    ROW_Y - ROW_STEP * index,
                    value,
                    ha="left" if x < 0.1 else "right",
                    va="center",
                    fontsize=6.7,
                )
            continue
        direct = scores.xs((key, "direct"), level=("level", "method")).loc[leads]
        assert direct.nodes.eq(expected_nodes[index]).all() and direct.dates.eq(69).all()
        ax.plot(leads, direct.ncrps, marker=marker, ms=3.0, lw=1.1, color=color, label=label)
        day = direct.loc[1]
        child = {"site": "sum_meters", "trust": "sum_sites"}.get(key)
        row = [
            (0.01, f"{label} ({day.nodes:.0f})"),
            (0.32, f"{day.nmae:.1f}"),
            (0.52, f"{scores.loc[(1, key, child), 'nmae']:.1f}" if child else "–"),
            (0.72, f"{scores.loc[(1, key, 'weekly_persistence'), 'nmae']:.1f}"),
            (0.98, f"{day.coverage80:.1f}%"),
        ]
        for x, value in row:
            table.text(
                x,
                ROW_Y - ROW_STEP * index,
                value,
                ha="left" if x < 0.1 else "right",
                va="center",
                fontsize=6.7,
            )
    ax.set(xlim=(0.65, 14.4), xticks=leads, xlabel="Days ahead", ylabel="Scaled CRPS (%)")
    # Include the observed score range while leaving headroom for the symbols.
    ax.margins(y=0.16)
    ax.grid(axis="y")
    ax.legend(
        loc="upper center",
        bbox_to_anchor=(0.50, -0.32),
        ncol=4,
        fontsize=5.9,
        columnspacing=0.7,
        handlelength=1.1,
    )
    fig.text(
        0.485,
        0.125,
        "Errors use each meter, site or trust mean as 100%. National: the sum of\n"
        "the trusts complete on each day, scaled day by day. Coverage counts\n"
        "readings inside the direct interval.",
        color=style.ASH,
        fontsize=6.2,
        va="center",
    )
    dest = HERE / "figures/hierarchy.pdf"
    fig.savefig(
        dest,
        metadata={"Title": "Forecast accuracy from meter to national total", "CreationDate": None},
    )
    plt.close(fig)


if __name__ == "__main__":
    main()
