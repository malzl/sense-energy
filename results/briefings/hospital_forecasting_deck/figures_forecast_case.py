"""Use one issued hospital forecast to explain the target, observations and benchmarks."""

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT / "code/scripts/deck"))
sys.path.insert(0, str(ROOT / "code/scripts/hospital_forecast"))
import _deck as style  # noqa: E402
from chronos3_verification import large_grid, large_scores  # noqa: E402
from design import load  # noqa: E402
from engineered_scores import SitePanel  # noqa: E402
from verification_examples import example_day  # noqa: E402


def new_figure():
    return plt.figure(figsize=(145.6 * style.MM, 53 * style.MM))


def save(fig, name, title):
    fig.savefig(HERE / f"figures/{name}.pdf", metadata={"Title": title, "CreationDate": None})
    plt.close(fig)


def forecast_day(history, target, row):
    fig = new_figure()
    origin = (row.issue.tz_localize(None) - row.day).total_seconds() / 3600
    for i, heading in enumerate(["At issue on Tuesday", "After the meters reported on Wednesday"]):
        x = 0.082 + 0.492 * i
        fig.text(x, 0.965, heading, weight="bold", va="top", fontsize=6.9)
        ax = fig.add_axes([x, 0.235, 0.385, 0.605])
        (meter,) = ax.plot(history.hour, history.meter, lw=0.93, color=style.CHARCOAL)
        band = ax.fill_between(
            target.hour, target.lower, target.upper, color=style.LIGHT_BLUE, alpha=0.56, lw=0
        )
        (median,) = ax.plot(target.hour, target["median"], lw=1.27, color=style.BLUE)
        ax.axvline(origin, color=style.ASH, lw=0.75, ls=(0, (3, 2)))
        ax.text(origin - 0.8, 151, "16:30", ha="right", fontsize=5.8, color=style.ASH)
        if i:
            ax.plot(target.hour, target.meter, lw=0.95, color=style.CHARCOAL)
        noon = target.loc[target.hour.eq(12)].iloc[0]
        ax.scatter(12, noon["median"], marker="o", s=15, color=style.BLUE, zorder=5)
        if i:
            ax.scatter(12, noon.meter, s=15, color=style.CHARCOAL, zorder=5)
        ax.set(
            xlim=(-24, 24),
            ylim=(30, 162),
            xticks=[-12, 0, 12, 24],
            xticklabels=["Tue noon", "Wed 00:00", "Wed noon", "24:00"],
            yticks=[40, 80, 120, 160],
        )
        if i == 0:
            ax.set_ylabel("Import (% of site training mean)")
        ax.tick_params(axis="x", labelsize=6, pad=2)
        ax.grid(axis="y")
    fig.legend(
        [meter, median, band],
        ["Meter reading", "Issued median", "Issued 80% interval"],
        loc="lower center",
        bbox_to_anchor=(0.50, 0.01),
        ncol=3,
        fontsize=6.3,
        frameon=False,
    )
    save(fig, "method", "Reading a hospital forecast at issue and after delivery")


def references(target, scores):
    fig = new_figure()
    fig.text(
        0.073, 0.965, "Three reference forecasts for the same Wednesday", weight="bold", va="top"
    )
    fig.text(0.565, 0.965, "Chronos-3 Large skill against each reference", weight="bold", va="top")
    ax = fig.add_axes([0.073, 0.245, 0.37, 0.57])
    right = fig.add_axes([0.583, 0.245, 0.375, 0.57])
    table = scores.pivot(index="lead", columns="model", values="site_nmae")
    methods = [
        ("last_reading", "Last reading", style.ASH, (0, (3, 2))),
        ("climatology", "Site climatology", style.TEXT_ORANGE, (0, (1.5, 1.3))),
        ("weekly_persistence", "Weekly persistence", style.BLUE, "-"),
    ]
    for model, label, color, line in methods:
        ax.plot(target.hour, target[model], lw=1.1, color=color, ls=line, label=label)
        skill = 100 * (1 - table.large_c32768 / table[model])
        right.plot(table.index, skill, marker="o", ms=2.8, lw=1.15, ls=line, color=color)
    ax.set(
        xlim=(0, 24),
        xticks=[0, 6, 12, 18, 24],
        xticklabels=["00", "06", "12", "18", "24"],
        ylabel="Import (% of site training mean)",
        xlabel="Target half-hour (local time)",
    )
    right.axhline(0, lw=0.6, color=style.STONE)
    right.set(
        xlim=(0.65, 14.4),
        ylim=(0, 80),
        xticks=[1, 2, 3, 7, 14],
        yticks=[0, 20, 40, 60, 80],
        xlabel="Days ahead",
        ylabel="Reduction in mean absolute error (%)",
    )
    for axis in (ax, right):
        axis.grid(axis="y")
    fig.legend(
        *ax.get_legend_handles_labels(),
        loc="lower center",
        bbox_to_anchor=(0.50, -0.005),
        ncol=3,
        fontsize=6.3,
        frameon=False,
    )
    save(fig, "references", "Forecast baselines and error reduction by lead time")


def verification_design():
    from design import DATES

    start, train_end, val, val_end, test, test_end = mdates.date2num(
        pd.to_datetime(DATES["main"]).to_pydatetime()
    )
    fig = new_figure()
    fig.text(0.01, 0.975, "Fit, choose settings, then score later dates", weight="bold", va="top")
    ax = fig.add_axes([0.015, 0.715, 0.965, 0.16])
    for lo, hi, c in [
        (start, train_end, style.BLUE),
        (val, val_end, style.TEXT_ORANGE),
        (test, test_end, style.TEXT_TEAL),
    ]:
        ax.barh(
            [0],
            [hi + 1 - lo],
            left=[lo],
            height=0.27,
            color=c,
        )
    ax.set(xlim=(start - 3, test_end + 3), ylim=(-0.4, 0.4))
    ax.axis("off")
    for x, label, align in [
        (0.016, "Training from Jun 2023", "left"),
        (0.638, "Validation\nApr–May 2025", "center"),
        (0.979, "Test\nJun 2025–May 2026", "right"),
    ]:
        fig.text(x, 0.734, label, va="top", ha=align, fontsize=6.3)
    fig.text(0.01, 0.49, "Five forecasts for one target day", weight="bold", va="top")
    ax = fig.add_axes([0.115, 0.115, 0.85, 0.30])
    for i, lead in enumerate([14, 7, 3, 2, 1]):
        issue = -lead + 16.5 / 24
        ax.plot([issue, 0.999], [i, i], color=style.STONE, lw=0.7)
        ax.scatter(issue, i, color=style.BLUE, s=12, zorder=3)
    ax.axvspan(0, 1, color=style.LIGHT_BLUE, alpha=0.65, ec="none")
    ax.text(0.5, -0.88, "Target day", ha="center", va="bottom", fontsize=6.2)
    ax.set(
        xlim=(-13.8, 1.3),
        ylim=(4.5, -0.85),
        yticks=range(5),
        yticklabels=["14 days", "7 days", "3 days", "2 days", "1 day"],
        xticks=[-13.3125, -6.3125, -2.3125, -0.3125],
        xticklabels=["28 May", "4 Jun", "8 Jun", "10 Jun"],
    )
    ax.tick_params(axis="y", length=0, pad=3, labelsize=5.8)
    ax.tick_params(axis="x", labelsize=5.9)
    ax.spines["left"].set_visible(False)
    save(fig, "verification_design", "Chronological evaluation and five issues for one day")


def main():
    out, keys, arrays = load("main")
    test = keys.loc[keys.split.eq("test")].reset_index(drop=True)
    panel = SitePanel(test, arrays)
    grid = large_grid(out, 1, panel.mask)
    history, target, row, _ = example_day(test, arrays, panel, grid)
    assert str(row.day.date()) == "2025-06-11"
    style.setup()
    forecast_day(history, target, row)
    references_table = pd.read_csv(out / "classic_benchmark/scores.csv")
    long = large_scores(out).query("arm == 'large_c32768'").rename(columns={"arm": "model"})
    references(target, pd.concat([references_table, long], ignore_index=True))
    verification_design()


if __name__ == "__main__":
    main()
