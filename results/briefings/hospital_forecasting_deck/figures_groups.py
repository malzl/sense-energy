"""Draw maximum-history Chronos-3 Large scores by site type, load shape and rating."""

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
SOURCE = ROOT / "results/experiments/hospital_forecast/main/chronos3/large/site_groups/native"
sys.path.insert(0, str(ROOT / "code/scripts/deck"))
import _deck as style  # noqa: E402


def new_figure():
    return plt.figure(figsize=(145.6 * style.MM, 53 * style.MM))


def save(fig, name, title):
    dest = HERE / "figures" / f"{name}.pdf"
    dest.parent.mkdir(exist_ok=True)
    fig.savefig(dest, metadata={"Title": title, "CreationDate": None})
    plt.close(fig)


def site_intervals(ax, data, labels):
    y = np.arange(len(data))
    ax.hlines(y, data.q25, data.q75, color=style.LIGHT_BLUE, lw=2.3)
    ax.scatter(data.site_ncrps, y, color=style.BLUE, s=12, zorder=3)
    ax.set(
        xlim=(0, 20.25),
        ylim=(y[-1] + 0.6, -0.6),
        xticks=[0, 5, 10, 15, 20],
        yticks=y,
        yticklabels=labels,
        xlabel="Day-ahead nCRPS (%)",
    )
    ax.spines["bottom"].set_bounds(0, 20)
    format_rows(ax)


def format_rows(ax):
    ax.spines["left"].set_visible(False)
    ax.tick_params(axis="y", length=0, pad=3.0)
    ax.grid(axis="x")


def draw_groups(day):
    fig = new_figure()
    fig.text(0.010, 0.970, "Hospital use (sites)", weight="bold", va="top")
    fig.text(0.550, 0.970, "Weekend import as % of weekday import (sites)", weight="bold", va="top")
    clinical_names = {
        "Day hospital or community clinic without beds": "Day hospital / no-bed clinic",
        "Mental health": "Mental health",
        "Treatment centre or clinic": "Treatment centre / clinic",
        "Other clinical types": "Other clinical",
        "General acute hospital": "General acute",
        "General healthcare": "General healthcare",
    }
    data = day.query("grouping == 'type'").set_index("group").loc[list(clinical_names)]
    labels = [f"{clinical_names[name]} ({row.sites})" for name, row in data.iterrows()]
    site_intervals(fig.add_axes([0.245, 0.245, 0.250, 0.630]), data, labels)

    clusters = day.query("grouping == 'cluster' and sites > 1").sort_values(
        "training_weekend_weekday_pct"
    )
    labels = [
        f"{row.training_weekend_weekday_pct:.0f}% ({row.sites})" for row in clusters.itertuples()
    ]
    site_intervals(fig.add_axes([0.658, 0.245, 0.316, 0.630]), clusters, labels)
    fig.text(
        0.010,
        0.025,
        "Dots show the mean site score. Lines span the middle 50% of site scores.",
        color=style.ASH,
        va="bottom",
    )
    save(fig, "groups", "Day-ahead forecast scores by hospital use and historical demand pattern")


def draw_efficiency(day, contrasts):
    fig = new_figure()
    fig.text(0.010, 0.970, "DEC operational rating (sites)", weight="bold", va="top")
    fig.text(0.485, 0.970, "Score difference between bands E–G and A–C", weight="bold", va="top")
    bands = day.query("grouping == 'dec'").set_index("group").loc[["A–C", "D", "E–G"]]
    labels = [f"{band} ({row.sites})" for band, row in bands.iterrows()]
    site_intervals(fig.add_axes([0.103, 0.255, 0.296, 0.615]), bands, labels)
    fig.text(0.010, 0.030, "Mean and middle 50% of site scores", va="bottom", color=style.ASH)
    ax = fig.add_axes([0.575, 0.255, 0.394, 0.615])
    for group, offset, color, marker, label in [
        ("dec", -0.12, style.BLUE, "o", "Bands agree"),
        ("dec_one_building", 0.12, style.TEXT_TEAL, "s", "One building"),
    ]:
        rows = contrasts[contrasts.grouping.eq(group)].set_index("lead").loc[[1, 14]]
        y = np.arange(len(rows)) + offset
        ax.hlines(y, rows.lower, rows.upper, color=color, lw=0.9)
        ax.scatter(rows.difference, y, color=color, marker=marker, s=13, label=label, zorder=3)
    ax.set(
        xlim=(-5.0, 10.1),
        ylim=(1.5, -0.5),
        xticks=[-5, 0, 5, 10],
        yticks=[0, 1],
        yticklabels=["1 day", "14 days"],
        xlabel="nCRPS difference (percentage points)",
    )
    ax.spines["bottom"].set_bounds(-5, 10)
    format_rows(ax)
    ax.axvline(0, color=style.ASH, lw=0.65)
    ax.legend(loc="lower center", bbox_to_anchor=(0.50, -0.42), ncol=2, handlelength=0.9)
    save(fig, "efficiency", "Site forecast scores by building operational rating and linkage rule")


def main():
    style.setup()
    day = pd.read_csv(SOURCE / "group_scores.csv").query("model == 'large_c32768' and lead == 1")
    contrasts = pd.read_csv(SOURCE / "contrasts.csv").query("model == 'large_c32768'")
    draw_groups(day)
    draw_efficiency(day, contrasts)


if __name__ == "__main__":
    main()
