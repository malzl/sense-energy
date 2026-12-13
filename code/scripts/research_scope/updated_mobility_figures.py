"""Aggregate-only figures for the licensed expanded mobility study."""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from updated_mobility import OUT

plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False})


def save(fig, name):
    fig.savefig(OUT / (name + ".png"), dpi=170, bbox_inches="tight")
    fig.savefig(OUT / (name + ".pdf"), bbox_inches="tight")
    plt.close(fig)


def model_comparison():
    scores = pd.read_csv(OUT / "foundation_electricity_scores.csv")
    values = scores.query("subset == 'all' and method == 'prev_day_2016'")
    names = {"chronos": "Chronos-2", "timestral": "Timestral-209M", "t0gamma": "T0-Gamma"}
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.1), layout="constrained")
    datasets = []
    for metric in ("half_hour_nmae", "capture_pct"):
        group = values[values.metric.eq(metric)].copy()
        group["label"] = group.family.map(names)
        datasets.append(group)
    visits = []
    for suffix, label in [
        ("", "Ridge"),
        ("_chronos", "Chronos-2"),
        ("_timestral", "Timestral-209M"),
        ("_t0gamma", "T0-Gamma"),
    ]:
        rows = pd.read_csv(OUT / f"national_visits{suffix}_scores.csv")
        visits.append(
            rows.query("method == 'm_peer_lags'")
            .rename(columns={"delta_pp": "delta"})
            .assign(label=label)
        )
    datasets.append(pd.concat(visits))
    for ax, data, title, xlabel in zip(
        axes,
        datasets,
        ["Half-hourly hospital import", "Battery peak reduction", "Daily NHS visits"],
        [
            "Error change (pp; lower is better)",
            "Capture change (pp; higher is better)",
            "Error change (pp; lower is better)",
        ],
        strict=True,
    ):
        y = np.arange(len(data))
        ax.axvline(0, c="#7c8888", lw=1)
        for i, row in enumerate(data.itertuples()):
            ax.plot([row.lo, row.hi], [i, i], color="#175d68", lw=2)
            ax.plot(row.delta, i, "o", color="#175d68")
        ax.set_yticks(y, data.label)
        ax.invert_yaxis()
        ax.set_xlabel(xlabel, fontsize=9)
        ax.set_title(title, fontsize=12)
    fig.suptitle("Change from adding lagged mobility", fontsize=14)
    fig.text(
        0.01,
        -0.075,
        "Matched 2024 forecasts. Whiskers show synchronized 14-day block intervals. Visit counts provided by The Oxford Partnership.",
        fontsize=8,
    )
    save(fig, "model_comparison")


def main():
    f, ax = plt.subplots(1, 2, figsize=(10, 3.8), layout="constrained")
    w = pd.read_csv(OUT / "clusters_weekday.csv")
    for row in w.itertuples():
        values = [getattr(row, d) for d in ["mon", "tue", "wed", "thu", "fri", "sat", "sun"]]
        ax[0].plot(
            ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"],
            values,
            marker="o",
            label=f"{row.venues} venues",
        )
    ax[0].axhline(1, c="gray", lw=0.8)
    ax[0].set_ylabel("Visits relative to each venue’s daily mean")
    ax[0].legend(frameon=False)
    ax[0].set_title("Two weekly visit patterns", loc="left")
    p = pd.read_csv(OUT / "event_response.csv").query("cohort=='meter_match' and stage=='during'")
    for j, (kind, color) in enumerate([("cold spell", "#216784"), ("heatwave", "#a44b25")]):
        a = p[p.kind == kind].set_index("outcome").loc[["visits", "mean_kw", "peak_kw"]]
        x = np.arange(3) + (j - 0.5) * 0.14
        ax[1].errorbar(
            x,
            a.change_pct,
            yerr=[a.change_pct - a.lo, a.hi - a.change_pct],
            fmt="o",
            color=color,
            capsize=3,
            label=kind,
        )
    ax[1].axhline(0, c="gray", lw=0.8)
    ax[1].set_xticks(range(3), ["Visits", "Mean import", "Peak import"])
    ax[1].set_ylabel("Change from matched weekdays (%)")
    ax[1].legend(frameon=False)
    ax[1].set_title("Local weather spells in 2024", loc="left")
    f.text(
        0.01,
        -0.05,
        "Event uncertainty uses 14-day blocks. Heat estimates cover four distinct dates. Source: The Oxford Partnership, SENSE and project weather/meter archives.",
        fontsize=8,
    )
    save(f, "visits_and_extremes")
    f, ax = plt.subplots(figsize=(7, 3.8), layout="constrained")
    v = pd.read_csv(OUT / "national_visits_scores.csv")
    e = pd.read_csv(OUT / "electricity_scores.csv")
    a = pd.concat([v.query("method=='m_peer_lags'"), e.query("method=='m_visit_lags'")])
    pos = np.arange(len(a))
    ax.errorbar(
        a.delta_pp,
        pos,
        xerr=[a.delta_pp - a.lo, a.hi - a.delta_pp],
        fmt="o",
        c="#175d68",
        capsize=4,
    )
    ax.set_yticks(
        pos, ["Visits · peer history", "Mean import · own visits", "Peak import · own visits"]
    )
    ax.axvline(0, c="gray", lw=1)
    ax.invert_yaxis()
    ax.set_xlabel("Change in normalized absolute error (percentage points; lower is better)")
    ax.set_title("Adding lagged mobility to the calendar and own-history baseline", loc="left")
    f.text(
        0.01,
        -0.05,
        "Held-out May–December 2024. Synchronized 14-day block intervals. Source: The Oxford Partnership and SENSE.",
        fontsize=8,
    )
    save(f, "forward_forecast_errors")


if __name__ == "__main__":
    main()
