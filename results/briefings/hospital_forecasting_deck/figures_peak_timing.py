"""Verify the height and time of the daily maximum of the Chronos-3 Large median forecast."""

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT / "code/scripts/deck"))
sys.path.insert(0, str(ROOT / "code/scripts/hospital_forecast"))
import _deck as style  # noqa: E402
from chronos3_verification import LARGE, large_grid  # noqa: E402
from design import load  # noqa: E402
from engineered_scores import SitePanel  # noqa: E402
from horizon_design import LEADS  # noqa: E402
from verification_examples import example_day  # noqa: E402


def main():
    out, keys, arrays = load("main")
    test = keys.loc[keys.split.eq("test")].reset_index(drop=True)
    panel = SitePanel(test, arrays)
    grid = large_grid(out, 1, panel.mask)
    _, day, example, _ = example_day(test, arrays, panel, grid)
    folders = out / "chronos3/verification"
    metrics = pd.concat([pd.read_csv(folders / f"d{h:02d}/scores.csv") for h in LEADS])
    peaks = metrics.loc[metrics.model.eq(LARGE) & metrics.task.eq("peak")]
    assert peaks.complete_site_days.eq(4720).all()
    scores = peaks.pivot(index="lead", columns="metric", values="value").loc[list(LEADS)]
    style.setup()
    fig = plt.figure(figsize=(145.6 * style.MM, 53 * style.MM))
    fig.text(0.006, 0.96, example.day.strftime("%A %d %B, one site"), va="top", weight="bold")
    ax = fig.add_axes([0.082, 0.269, 0.404, 0.54])
    for column, colour, line, label, offset in [
        ("meter", style.CHARCOAL, "-", "Meter reading", (-8, 4)),
        ("median", style.BLUE, "--", "Forecast median", (10, 4)),
    ]:
        ax.plot(day.hour, day[column], color=colour, ls=line, lw=0.95, label=label)
        i = day[column].idxmax()
        hour = day.loc[i, "hour"]
        value = day.loc[i, column]
        ax.plot(hour, value, "o", ms=3, color=colour)
        rounded_minutes = round(60 * hour)
        time = f"{rounded_minutes // 60:02d}:{rounded_minutes % 60:02d}"
        ax.annotate(
            time,
            (hour, value),
            xytext=offset,
            textcoords="offset points",
            ha="right" if offset[0] < 0 else "left",
            color=colour,
            fontsize=6.1,
        )
    ax.set(
        xlim=(0, 24),
        ylim=(51, 128),
        xticks=[0, 6, 12, 18, 24],
        yticks=[60, 80, 100, 120],
        xlabel="Local time (hour)",
        ylabel="Import (% of training mean)",
    )
    ax.grid(axis="y")
    ax.spines["left"].set_visible(False)
    ax.legend(loc="upper left", bbox_to_anchor=(-0.05, 1.24), ncol=2, fontsize=6.05)

    fig.text(0.543, 0.96, "Peaks on 4,720 complete site-days", va="top", weight="bold")
    table = fig.add_axes([0.543, 0.191, 0.447, 0.651])
    table.set(xlim=(0, 1), ylim=(0, 1))
    table.axis("off")
    table.text(0.0, 0.96, "Lead\n(days)", va="top", color=style.ASH)
    for x, label in [
        (0.32, "Height\nerror (%)"),
        (0.598, "Timing\nerror (h)"),
        (0.866, "Within\n1 hour (%)"),
    ]:
        table.text(x, 0.96, label, va="top", ha="center", color=style.ASH, linespacing=1.1)
    table.plot([0, 1], [0.72, 0.72], color=style.STONE, lw=0.6)
    for i, row in enumerate(scores.itertuples()):
        y = 0.625 - 0.135 * i
        table.text(0.0, y, f"{row.Index:d}", va="center")
        for x, value in [
            (0.32, row.height_mae_pct),
            (0.598, row.median_abs_timing_hours),
            (0.866, row.first_within_one_hour_pct),
        ]:
            table.text(x, y, f"{value:.1f}", va="center", ha="center")

    fig.text(
        0.006,
        0.04,
        "Dots mark the first maximum of each curve.",
        va="bottom",
        fontsize=6.1,
        color=style.ASH,
    )
    fig.text(
        0.543,
        0.04,
        "Height uses mean absolute error. Timing uses\nmedian absolute error and the first tied peak.",
        va="bottom",
        fontsize=6.1,
        color=style.ASH,
    )
    fig.savefig(
        HERE / "figures/peak_timing.pdf",
        metadata={"Title": "Height and timing of site import peaks", "CreationDate": None},
    )
    plt.close(fig)


if __name__ == "__main__":
    main()
