"""Draw the main forecasting results using the archived paired evaluation tables."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from figure_style import configure, panel

HERE = Path(__file__).resolve().parent
MAIN = HERE.parents[3] / "results/experiments/hospital_forecast/main"
DENSE = MAIN / "special_days"

INK = "#20272C"
MUTED = "#536168"
BLUE = "#0072B2"
ORANGE = "#B34C00"
GREEN = "#00765E"
PURPLE = "#825388"


def scheduled(fig):
    score = pd.read_csv(MAIN / "horizons/site_scores.csv").query("group == 'scheduled'")
    pair = pd.read_csv(MAIN / "engineering/stack_scores.csv").query("model == 'fixed_pair'")
    models = [
        ("seasonal_sarima", "Seasonal ARIMA", "#677277", (0, (5, 2)), "^"),
        ("seasonal_ema", "Seasonal EMA", "#556468", (0, (1, 2)), "s"),
        ("chronos2_load", "Chronos-2", BLUE, "-", "o"),
        ("t0gamma_load", "T0-gamma", PURPLE, (0, (3, 2)), "D"),
        ("lgb_q_calendar", "Calendar LightGBM", ORANGE, "-", "x"),
        ("fixed_pair", "Combination", GREEN, "-", "P"),
    ]
    panel(fig, 0.015, 0.960, "a", "Scheduled test dates")
    ax = fig.add_axes([0.098, 0.590, 0.604, 0.317])
    data = pd.concat([score, pair])
    endpoints = []
    for key, name, colour, style, marker in models:
        block = data[data.model.eq(key)].sort_values("lead")
        assert block.lead.tolist() == [1, 2, 3, 7, 14]
        assert block.rows.eq(239703).all() and block.dates.eq(69).all()
        endpoints.append((block.site_ncrps.iloc[-1], name, colour))
        ax.plot(
            block.lead,
            block.site_ncrps,
            color=colour,
            label=name,
            linestyle=style,
            marker=marker,
            markersize=3.4,
            lw=1.4,
        )
    ax.set(
        xlim=(0.7, 14.5),
        xticks=[1, 2, 3, 7, 14],
        ylim=(8.9, 17.4),
        yticks=[9, 11, 13, 15, 17],
        xlabel="Forecast lead (days)",
        ylabel="Site-normalised CRPS (%)",
    )
    # Separate close endpoints in physical reading order; leaders retain their true ordinate.
    endpoints.sort()
    minimum_spacing = 0.85
    label_y = np.array([entry[0] for entry in endpoints])
    for n in range(len(label_y) - 2, -1, -1):
        label_y[n] = min(label_y[n], label_y[n + 1] - minimum_spacing)
    for (value, name, colour), y in zip(endpoints, label_y, strict=True):
        ax.plot([14.1, 14.9, 15.1], [value, y, y], color=colour, lw=0.7, clip_on=False)
        ax.text(15.25, y, name, va="center", color=colour, clip_on=False)


def calendar(fig):
    score = pd.read_csv(DENSE / "dense_scores.csv").query("dimension == 'calendar_kind'")
    by_kind = score.set_index(["model", "group"])
    models = [("chronos2_load_common13", "Chronos-2", BLUE), ("lgb_q_calendar", "LightGBM", ORANGE)]
    panel(fig, 0.015, 0.435, "b", "Day-ahead scores")
    ax = fig.add_axes([0.092, 0.110, 0.350, 0.252])
    for n, (model, label, colour) in enumerate(models):
        rows = [by_kind.loc[model, kind] for kind in ("ordinary day", "bank holiday")]
        assert [row.dates for row in rows] == [322, 7]
        bars = ax.bar(
            np.arange(2) + (n - 0.5) * 0.32,
            [row.site_ncrps for row in rows],
            width=0.29,
            color=colour,
            label=label,
        )
        ax.bar_label(bars, fmt="%.2f", padding=2)
    ax.set(ylim=(0, 27), yticks=[0, 5, 10, 15, 20, 25], ylabel="Site-normalised CRPS (%)")
    ax.set_xticks([0, 1], ["Ordinary day", "Bank holiday"])
    ax.legend(
        loc="lower center",
        bbox_to_anchor=(0.48, 1.00),
        ncol=2,
        handlelength=1,
        columnspacing=1.2,
        borderaxespad=0,
    )


def matched(fig):
    table = pd.read_csv(DENSE / "matched_calendar_complete_d1_summary.csv")
    f = table.query("model == 'chronos2_load' and family == 'calendar'").set_index(
        ["group", "metric"]
    )
    groups = ["1–3 days before", "bank holiday", "1–3 days after"]
    panel(fig, 0.519, 0.435, "c", "Matched weekdays")
    ax = fig.add_axes([0.613, 0.110, 0.350, 0.252])
    ax.axhline(0, color=MUTED, lw=0.8)
    for j, (metric, label, colour, marker) in enumerate(
        [("observed_pct", "Observed", INK, "o"), ("forecast_pct", "Chronos-2", BLUE, "D")]
    ):
        for i, group in enumerate(groups):
            row = f.loc[group, metric]
            assert row.dates == [13, 7, 13][i]
            x = i + (j - 0.5) * 0.28
            lower, upper = row.leave_one_episode_out_min, row.leave_one_episode_out_max
            ax.vlines(x, lower, upper, lw=1.3, color=colour)
            ax.hlines([lower, upper], x - 0.035, x + 0.035, lw=1, color=colour)
            ax.plot(
                x,
                row.difference,
                color=colour,
                marker=marker,
                lw=0,
                ms=4.2,
                label=label if i == 0 else None,
            )
    ax.set(
        ylim=(-26, 5),
        xlim=(-0.47, 2.45),
        yticks=[-25, -20, -15, -10, -5, 0, 5],
        ylabel="Change (% of site training mean)",
    )
    ax.set_xticks(np.arange(3), ["1–3 days\nbefore", "Bank\nholiday", "1–3 days\nafter"])
    ax.legend(
        loc="lower center",
        bbox_to_anchor=(0.47, 1.00),
        ncol=2,
        handlelength=1,
        columnspacing=1.2,
        borderaxespad=0,
    )


def main():
    configure()
    fig = plt.figure(figsize=(180 / 25.4, 129 / 25.4))
    scheduled(fig)
    calendar(fig)
    matched(fig)
    fig.savefig(
        HERE / "forecast_skill.pdf", metadata={"Title": "Forecast skill by lead and calendar"}
    )
    plt.close(fig)


if __name__ == "__main__":
    main()
