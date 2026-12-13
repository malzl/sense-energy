"""Compare Chronos checkpoints and meter history on the same held-out half-hours."""

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT / "code/scripts/deck"))
sys.path.insert(0, str(ROOT / "code/scripts/hospital_forecast"))
import _deck as style  # noqa: E402
from design import OUT  # noqa: E402
from horizon_design import LEADS  # noqa: E402


def main():
    scores = pd.read_csv(OUT / "main/classic_benchmark/proper_scores/scores.csv").rename(
        columns={"model": "arm"}
    )
    style.setup()
    fig = plt.figure(figsize=(145.6 * style.MM, 53 * style.MM))
    axes = [fig.add_axes([0.081 + i * 0.50, 0.315, 0.381, 0.55]) for i in range(2)]
    methods = [
        ("chronos2_c672", "Chronos-2, 672", style.ASH, "--", "x"),
        ("chronos3_c672", "Chronos-3 Base, 672", style.TEXT_TEAL, "--", "s"),
        ("large_c672", "Chronos-3 Large, 672", style.TEXT_ORANGE, "--", "o"),
        ("chronos2_c8192", "Chronos-2, 8,192", style.ASH, "-", "+"),
        ("chronos3_c32768", "Chronos-3 Base, 32,768", style.TEXT_TEAL, "-", "s"),
        ("large_c32768", "Chronos-3 Large, 32,768", style.TEXT_ORANGE, "-", "o"),
    ]
    for arm, label, colour, line, marker in methods:
        rows = scores[scores.arm.eq(arm)].sort_values("lead")
        if rows.empty:
            continue
        assert rows.rows.eq(239703).all() and rows.sites.eq(77).all() and rows.dates.eq(69).all()
        # Isolated marks indicate leads with a completed comparator replay.
        if rows.lead.tolist() != list(LEADS):
            line = "none"
        for ax, metric in zip(axes, ["site_ncrps", "coverage80"], strict=True):
            ax.plot(
                rows.lead,
                rows[metric],
                color=colour,
                ls=line,
                marker=marker,
                # The hollow Base squares remain visible where the two sizes agree.
                ms=4.2 if arm.startswith("chronos3") else 2.8,
                markerfacecolor="none" if arm.startswith("chronos3") else colour,
                markeredgewidth=0.75,
                lw=1.15 if arm == "large_c32768" else 0.85,
                label=label,
            )
    for x, ax, heading in zip(
        (0.081, 0.581),
        axes,
        ["Site-scaled CRPS (%)", "Readings inside the 80% interval (%)"],
        strict=True,
    ):
        fig.text(x, 0.973, heading, va="top", weight="bold")
        ax.set(xlim=(0.5, 14.55), xticks=LEADS, xlabel="Days ahead")
        ax.grid(axis="y")
    axes[1].axhline(80, color=style.ASH, lw=0.7, ls=(0, (2, 2)), zorder=0)
    axes[1].set_yticks(np.arange(70, 101, 5))
    axes[1].set_ylim(70, 100)
    h, labels = axes[0].get_legend_handles_labels()
    # Matplotlib fills legend columns first. Each column represents one checkpoint.
    by_label = dict(zip(labels, h, strict=True))
    order = [methods[i][1] for i in (0, 3, 1, 4, 2, 5) if methods[i][1] in by_label]
    fig.legend(
        [by_label[k] for k in order],
        order,
        loc="lower center",
        bbox_to_anchor=(0.5, 0.008),
        ncol=3,
        fontsize=6.1,
        columnspacing=2.2,
        frameon=False,
    )
    fig.savefig(
        HERE / "figures/large.pdf",
        metadata={
            "Title": "Chronos accuracy and interval coverage by history length",
            "CreationDate": None,
        },
    )
    plt.close(fig)


if __name__ == "__main__":
    main()
