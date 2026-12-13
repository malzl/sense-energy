"""Verify probabilistic hospital forecasts on the common panel and score one worked example."""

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
from chronos3_verification import LARGE, large_grid  # noqa: E402
from design import load  # noqa: E402
from engineered_scores import SitePanel  # noqa: E402
from spatial import LEVELS  # noqa: E402
from uncertainty import crps  # noqa: E402
from verification_examples import example_day  # noqa: E402

METHODS = {
    LARGE: ("Chronos-3 Large", style.BLUE, "o"),
    "lgb_q_calendar": ("Tree-based model", style.TEXT_TEAL, "s"),
}
LEADS = [1, 2, 3, 7, 14]


def save(fig, name, title):
    fig.savefig(HERE / f"figures/{name}.pdf", metadata={"Title": title, "CreationDate": None})
    plt.close(fig)


def reliability(hits):
    fig = plt.figure(figsize=(145.6 * style.MM, 53 * style.MM))
    for i, lead in enumerate((1, 14)):
        ax = fig.add_axes([0.11 + 0.455 * i, 0.26, 0.32, 0.655])
        ax.set_aspect("equal", adjustable="box")
        ax.plot(
            [0, 100], [0, 100], color=style.ASH, ls=(0, (3, 2)), lw=0.8, label="Perfect calibration"
        )
        for model, (label, colour, marker) in METHODS.items():
            observed = hits[(hits.lead == lead) & (hits.model == model)]
            ax.plot(
                100 * observed.level,
                observed.below_pct,
                color=colour,
                marker=marker,
                markevery=max(1, len(observed) // 10),
                ms=2.2,
                lw=0.9,
                label=label,
                zorder=3,
            )
        ax.set(
            xlim=(0, 100),
            ylim=(0, 100),
            xticks=[0, 25, 50, 75, 100],
            yticks=[0, 25, 50, 75, 100],
            xlabel="Forecast percentile (%)",
        )
        if i == 0:
            ax.set_ylabel("Readings below forecast (%)")
        ax.set_title(
            "One day ahead" if lead == 1 else "Fourteen days ahead",
            loc="left",
            weight="bold",
            fontsize=7.1,
            pad=2.5,
        )
        ax.grid(lw=0.30)
    handles, labels = ax.get_legend_handles_labels()
    fig.legend(
        handles, labels, loc="lower center", ncol=3, bbox_to_anchor=(0.5, 0.005), columnspacing=2.6
    )
    save(fig, "reliability", "Reliability at every issued quantile at one and fourteen days")


def sharpness(scores, y, q, levels=LEVELS):
    fig = plt.figure(figsize=(145.6 * style.MM, 53 * style.MM))
    width = fig.add_axes([0.10, 0.26, 0.32, 0.62])
    for model, (name, colour, marker) in METHODS.items():
        series = scores.xs(model).loc[LEADS]
        width.plot(LEADS, series.width80_kwh, color=colour, marker=marker, ms=3, lw=1.2, label=name)
    width.set(
        xlim=(0.5, 14.5),
        ylim=(0, 70),
        xticks=LEADS,
        yticks=[0, 20, 40, 60],
        xlabel="Days ahead",
        ylabel="Mean width (kWh for each half-hour)",
    )
    width.set_title("Width of the 80% interval", loc="left", fontsize=7.0, weight="bold", pad=5)
    width.grid(axis="y")
    width.legend(
        loc="upper left",
        bbox_to_anchor=(-0.19, -0.25),
        ncol=2,
        fontsize=6.0,
        columnspacing=1.0,
        handlelength=1.2,
    )

    distribution = fig.add_axes([0.598, 0.26, 0.374, 0.62])
    # Constant quantile tails and linear interpolation match the scored forecast.
    low = 25 * np.floor((min(y, q.min()) - 1) / 25)
    high = 25 * np.ceil((max(y, q.max()) + 1) / 25)
    distribution.plot(
        [low, *q[:1], *q, *q[-1:], high],
        [0, 0, *100 * levels, 100, 100],
        color=style.TEXT_ORANGE,
        lw=1.25,
        label="Chronos-3 Large",
    )
    distribution.plot(
        [low, y, y, high],
        [0, 0, 100, 100],
        color=style.CHARCOAL,
        lw=1.15,
        ls=(0, (3.4, 1.8)),
        label="Meter reading",
    )
    distribution.set(
        xlim=(low, high),
        ylim=(-2, 103),
        xticks=np.linspace(low, high, 5),
        yticks=[0, 25, 50, 75, 100],
        xlabel="Grid import (% of site training mean)",
        ylabel="Cumulative probability (%)",
    )
    distribution.set_title(
        "One half-hour at noon on 11 June", loc="left", fontsize=7.0, weight="bold", pad=5
    )
    distribution.grid(axis="y")
    distribution.legend(
        loc="upper center", bbox_to_anchor=(0.5, -0.25), ncol=2, fontsize=6.0, handlelength=1.5
    )
    # Integrate the squared CDF difference, also checked independently at every linear segment.
    value = crps(np.array([y]), q[None, :], levels)[0]
    breaks = np.unique(np.r_[q, y])
    area = 0.0
    for left, right in zip(breaks[:-1], breaks[1:], strict=True):
        at = (left + right) / 2 + np.array([-1, 1]) * (right - left) / (2 * np.sqrt(3))
        probabilities = np.interp(at, q, levels, left=0, right=1)
        errors = (probabilities - float(left >= y)) ** 2
        area += (right - left) * errors.mean()
    assert np.isclose(value, area)
    print(
        f"Worked example: reading {y:.2f}%, median {q[list(levels).index(0.5)]:.2f}%, CRPS {value:.3f}% of training mean"
    )
    save(fig, "sharpness", "Interval widths by lead and the distribution for the noon example")


def main():
    style.setup()
    out, issues, arrays = load("main")
    scores = pd.read_csv(out / "classic_benchmark/proper_scores/scores.csv")
    scores["model"] = scores.model.replace({"large_c32768": LARGE})
    scores = scores.loc[scores.model.isin(METHODS)].set_index(["model", "lead"])
    assert scores.rows.eq(239703).all() and scores.sites.eq(77).all() and scores.dates.eq(69).all()
    test = issues.query("split == 'test'").reset_index(drop=True)
    panel = SitePanel(test, arrays)
    assert len(panel.y) == 239703 and panel.ns == 77 and panel.dates == 69
    hits = pd.read_csv(out / "classic_benchmark/proper_scores/quantiles.csv")
    hits["model"] = hits.model.replace({"large_c32768": LARGE})
    reliability(hits)
    grid = large_grid(out, 1, panel.mask)
    _, day, row, _ = example_day(test, arrays, panel, grid)
    noon = day.index[day.hour.eq(12)].item()
    from verification_examples import training_meter

    with np.load(out / "chronos3/native/d01/large_c32768.npz") as a:
        ix = pd.Index(a["row"]).get_loc(row.name)
        q = (
            a["forecast"][ix, noon].astype(float)
            * 100
            / np.nanmean(training_meter(arrays)[1][:, row.j])
        )
        sharpness(scores, day.loc[noon, "meter"], q, a["levels"])


if __name__ == "__main__":
    main()
