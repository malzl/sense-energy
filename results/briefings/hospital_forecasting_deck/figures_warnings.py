"""Show the observed outcomes of day-ahead high-import warnings."""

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
sys.path.insert(0, str(ROOT / "code/scripts/deck"))
import _deck as style  # noqa: E402


def main():
    source = ROOT / "results/experiments/hospital_forecast/main/chronos3/verification/d01"
    records = pd.read_csv(source / "warning_counts.csv")
    rules = records.query("model == 'chronos3_large_c32768'").set_index("rule")
    assert set(rules.index) == {"median", "upper90", "always"}
    total = rules[["hits", "misses", "false_alarms", "correct_quiet"]].sum(axis=1)
    assert total.eq(239703).all() and (rules.hits + rules.misses).eq(21137).all()
    np.testing.assert_allclose(
        rules.event_detection, 100 * rules.hits / (rules.hits + rules.misses)
    )
    false = 100 * rules.false_alarms / (rules.false_alarms + rules.hits)
    np.testing.assert_allclose(false, 100 - rules.positive_predictive_value)

    style.setup()
    fig = plt.figure(figsize=(145.6 * style.MM, 53 * style.MM))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set(xlim=(0, 1), ylim=(0, 1))
    ax.axis("off")
    for x, label in [
        (0.007, "Median rule: hits, misses and false alarms"),
        (0.532, "Three warning rules"),
    ]:
        ax.text(x, 0.965, label, fontsize=7.0, weight="bold", va="top")

    median = rules.loc["median"]
    cols = (0.142, 0.315)
    for x, label in zip(cols, ["High reading", "Other reading"], strict=True):
        ax.text(x + 0.080, 0.755, label, ha="center", va="center", fontsize=6.9)
    for y, row_label, cells in [
        (0.575, "Warning", [("hits", "Hits"), ("false_alarms", "False alarms")]),
        (0.325, "No warning", [("misses", "Misses"), ("correct_quiet", "Correct rejections")]),
    ]:
        ax.text(0.007, y, row_label, va="center", fontsize=7.0)
        for x, (field, label) in zip(cols, cells, strict=True):
            ax.add_patch(Rectangle((x, y - 0.115), 0.16, 0.23, color=style.SHELL, lw=0))
            ax.text(
                x + 0.08,
                y + 0.03,
                f"{median[field]:,.0f}",
                ha="center",
                va="center",
                fontsize=9.0,
                color=style.OXFORD_BLUE,
            )
            ax.text(
                x + 0.08, y - 0.059, label, ha="center", va="center", fontsize=6.3, color=style.ASH
            )
    for x, label in [
        (0.737, "High readings\ndetected (%)"),
        (0.913, "Warnings that\nwere false (%)"),
    ]:
        ax.text(x, 0.762, label, ha="center", va="center", fontsize=6.9)
    for y, (rule, label) in zip(
        [0.58, 0.408, 0.236],
        [("median", "Median"), ("upper90", "90th percentile"), ("always", "Always warn")],
        strict=True,
    ):
        ax.text(0.532, y, label, va="center", fontsize=6.8)
        for x, val, ink in [
            (0.689, rules.loc[rule, "event_detection"], style.BLUE),
            (0.869, false[rule], style.TEXT_ORANGE),
        ]:
            ax.plot(
                [x, x + 0.101],
                [y - 0.035, y - 0.035],
                lw=2.2,
                solid_capstyle="butt",
                color=style.SHELL,
            )
            ax.plot(
                [x, x + 0.101 * val / 100],
                [y - 0.035, y - 0.035],
                lw=2.2,
                solid_capstyle="butt",
                color=ink,
            )
            ax.text(x + 0.0505, y + 0.033, f"{val:.1f}", va="center", ha="center", fontsize=7.4)
    ax.text(
        0.007,
        0.047,
        "Counts are half-hour readings. High demand occurred in 21,137 of 239,703 readings (8.8%).",
        color=style.ASH,
        fontsize=6.5,
    )
    fig.savefig(
        HERE / "figures/warnings.pdf",
        metadata={"Title": "Day-ahead high-demand warning outcomes", "CreationDate": None},
    )
    plt.close(fig)


if __name__ == "__main__":
    main()
