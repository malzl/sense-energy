"""Draw shared high-demand errors and the forecast test with nearby meter readings."""

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
SOURCE = ROOT / "results/papers/hospital_forecasting/revision"
sys.path.insert(0, str(ROOT / "code/scripts/deck"))
import _deck as style  # noqa: E402


def main():
    pairs = pd.read_csv(SOURCE / "spatial_summary.csv")
    (event,) = pairs.query(
        "lead == 1 and metric == 'upper_pct' and conditioning == 'clock and elapsed lead'"
    ).itertuples(index=False)
    assert event.matched_triples == 302 and event.focal_sites == 77
    changes = (
        pd.read_csv(SOURCE / "spatial_forecast_changes.csv")
        .query("model == 'gp_matched_shrink' and reference == 'own' and metric == 'site_ncrps'")
        .sort_values("lead")
    )
    assert changes.lead.tolist() == [1, 2, 3, 7, 14] and changes.dates.eq(69).all()

    style.setup()
    fig = plt.figure(figsize=(145.6 * style.MM, 53 * style.MM))
    for x, heading in [
        (0.01, "When one site exceeded its forecast 90th percentile"),
        (0.52, "Score change with nearby meter readings"),
    ]:
        fig.text(x, 0.975, heading, fontsize=6.7, weight="bold", va="top")

    left = fig.add_axes([0.11, 0.25, 0.33, 0.59])
    values = [event.peer, event.control]
    left.bar([0, 1], values, width=0.56, color=[style.BLUE, style.MID_GREY])
    for x, value in enumerate(values):
        left.text(x, value + 0.6, f"{value:.1f}%", ha="center", va="bottom", fontsize=7.6)
    left.set(
        xlim=(-0.60, 1.60),
        ylim=(0, 22.8),
        xticks=[0, 1],
        xticklabels=["Similar past\nload changes", "Comparison at a\nsimilar distance"],
        yticks=[0, 5, 10, 15, 20],
        ylabel="Other site above its own\n90th percentile (%)",
    )
    left.tick_params(axis="x", length=0, pad=5)
    left.grid(axis="y")
    left.spines["left"].set_visible(False)

    right = fig.add_axes([0.602, 0.25, 0.376, 0.59])
    right.axvline(0, color=style.ASH, lw=0.8, ls=(0, (3, 2)))
    right.errorbar(
        changes.change,
        range(len(changes)),
        xerr=[changes.change - changes.lo, changes.hi - changes.change],
        fmt="o",
        ms=3.0,
        capsize=2.3,
        color=style.TEXT_TEAL,
        lw=1.0,
        zorder=3,
    )
    right.set(
        xlim=(-0.031, 0.053),
        ylim=(4.5, -0.5),
        yticks=range(5),
        yticklabels=[f"{n} day" if n == 1 else f"{n} days" for n in changes.lead],
        xticks=[-0.02, 0, 0.02, 0.04],
        xticklabels=["−0.02", "0", "+0.02", "+0.04"],
        xlabel="Change in scaled CRPS (percentage points)\nBelow zero is better",
    )
    right.tick_params(axis="y", length=0, pad=3)
    right.grid(axis="x")
    right.spines["left"].set_visible(False)

    output = HERE / "figures" / "spatial.pdf"
    output.parent.mkdir(exist_ok=True)
    fig.savefig(
        output,
        metadata={
            "Title": "Spatial and temporal patterns in hospital forecasts",
            "CreationDate": None,
        },
    )
    plt.close(fig)


if __name__ == "__main__":
    main()
