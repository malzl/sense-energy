"""Reproduce the weather and mobility comparisons from their paired evaluations."""

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from figure_style import configure, panel

HERE = Path(__file__).resolve().parent
REV = HERE.parent / "revision"

BLUE, RUST, GREY = "#39729A", "#A56442", "#686868"
GROUPS = ("Cooling by at least 3 C", "Within 3 C", "Warming by at least 3 C")
PROFILES = ("visits", "meter", "meter_visits")


def assemble():
    mobility = HERE.parents[3] / "results/experiments/hospital_forecast/mobility/engineering"
    weather = pd.read_csv(REV / "weather_contrasts.csv")
    tree = weather.query("model == 'lgb_q_weather' and ref == 'lgb_q_calendar'")
    mobile = pd.read_csv(REV / "mobility_profile_summary.csv")
    profiles = mobile.query(
        "sample == 'Nov-Dec 2024' and window == 'daytime' and kind == 'paired_mae'"
    )
    joint = pd.read_csv(mobility / "vis_paired.csv")
    activity = joint.query("model == 'raw' and reference == 'calendar' and metric == 'site_ncrps'")
    support = pd.read_csv(mobility / "vis_scores.csv").query("model == 'raw'").set_index("lead")
    output = []
    for lead in (1, 2):
        all_rows = tree.query("lead == @lead and group == 'All'").iloc[0]
        subtotal = 0
        for group in GROUPS:
            row = tree.query("lead == @lead and group == @group").iloc[0]
            subtotal += row.rows
            output.append(
                dict(
                    panel="a",
                    series=group,
                    lead=lead,
                    value=row.delta_ncrps_pp,
                    lower=row.lo,
                    upper=row.hi,
                    units="nCRPS change, percentage points",
                    site_halfhours=row.rows,
                    dates=row.dates,
                    sites=row.sites,
                    source="weather_contrasts",
                )
            )
        assert subtotal == 239703 == all_rows.rows
    endpoints = ["Warming to at most 10 C", "Warming to >10 and <18 C", "Warming to at least 18 C"]
    for group in endpoints:
        row = tree.query("lead==2 and group==@group").iloc[0]
        output.append(
            dict(
                panel="a_adjustment",
                series=group,
                lead=2,
                value=row.site_adjustment_median_pct,
                lower=row.site_adjustment_p25_pct,
                upper=row.site_adjustment_p75_pct,
                units="site median adjustment of forecast median, percent of observed import",
                interval="interquartile range across sites",
                site_halfhours=row.rows,
                dates=row.dates,
                sites=row.sites,
                source="weather_contrasts",
            )
        )
    for model in PROFILES:
        row = profiles[profiles.model.eq(model)].iloc[0]
        output.append(
            dict(
                panel="b",
                series=f"{model} minus {row.reference}",
                value=row.estimate,
                lower=row.lower,
                upper=row.upper,
                units="retention MAE change, percentage points",
                sites=row.sites,
                trusts=row.trusts,
                source="mobility_profile_summary",
            )
        )
    for row in activity.sort_values("lead").itertuples():
        n = support.loc[row.lead]
        output.append(
            dict(
                panel="c",
                series="Footfall and road traffic minus calendar",
                lead=row.lead,
                value=row.change,
                lower=row.lo,
                upper=row.hi,
                units="nCRPS change, percentage points",
                site_halfhours=n.rows,
                sites=n.sites,
                dates=row.dates,
                source="vis_paired",
            )
        )
    frame = pd.DataFrame(output)
    frame["interval"] = frame["interval"].fillna("95% paired bootstrap interval")
    return frame


def points(ax, frame, x, color, marker, label=None):
    val = frame.value.to_numpy()
    lo = frame.lower.to_numpy()
    hi = frame.upper.to_numpy()
    ax.errorbar(
        x,
        val,
        yerr=[val - lo, hi - val],
        ls="none",
        marker=marker,
        ms=4.2,
        mew=0.85,
        capsize=2.8,
        elinewidth=1.15,
        color=color,
        label=label,
        zorder=3,
    )


def main(from_csv=False):
    configure()
    source = HERE.parent / "context_source_data.csv"
    if from_csv:
        data = pd.read_csv(source)
    else:
        data = assemble()
        data.to_csv(source, index=False)
    fig = plt.figure(figsize=(180 / 25.4, 108 / 25.4))
    panel(fig, 0.012, 0.964, "a", "Issued temperature")
    a = fig.add_axes([0.107, 0.635, 0.335, 0.232])
    x = np.arange(3)
    for lead, dx, color, marker in [(1, -0.10, BLUE, "o"), (2, 0.10, RUST, "D")]:
        d = data.query("panel == 'a' and lead == @lead").set_index("series").loc[list(GROUPS)]
        points(a, d, x + dx, color, marker, f"{lead} day" if lead == 1 else f"{lead} days")
    a.axhline(0, color=GREY, lw=0.7, ls=(0, (3, 2)))
    a.set(
        ylim=(-1.12, 0.15),
        xlim=(-0.48, 2.48),
        yticks=[-1, -0.5, 0],
        xticks=x,
        xticklabels=["Cooler", "Stable", "Warmer"],
        ylabel="Change in site nCRPS (pp)",
    )
    a.legend(
        loc="lower center",
        bbox_to_anchor=(0.50, 1.005),
        ncol=2,
        handlelength=1,
        handletextpad=0.3,
        columnspacing=1.1,
        borderaxespad=0,
    )

    adj = fig.add_axes([0.643, 0.635, 0.329, 0.232])
    endpoints = data[data.panel.eq("a_adjustment")]
    adj.axvline(0, color=GREY, lw=0.7, ls=(0, (3, 2)))
    adj.errorbar(
        endpoints.value,
        x,
        xerr=[endpoints.value - endpoints.lower, endpoints.upper - endpoints.value],
        fmt="o",
        ms=4,
        capsize=2,
        lw=1.15,
        color=BLUE,
    )
    adj.set(
        xlim=(-2.2, 6),
        ylim=(2.55, -0.55),
        xticks=[-2, 0, 2, 4, 6],
        yticks=x,
        yticklabels=["≤10 °C", "10–18 °C", "≥18 °C"],
        xlabel="Median forecast adjustment (%)",
    )
    adj.tick_params(axis="y", length=0)
    adj.spines["left"].set_visible(False)
    adj.set_title("After warming, 2-day lead", loc="left", pad=5)

    panel(fig, 0.012, 0.432, "b", "Weekend daytime import")
    panel(fig, 0.528, 0.432, "c", "Footfall and road traffic")
    ax = fig.add_axes([0.107, 0.150, 0.335, 0.227])
    d = data[data.panel.eq("b")]
    points(ax, d, x, BLUE, "o")
    ax.axhline(0, color=GREY, lw=0.7, ls=(0, (3, 2)))
    ax.set(
        xlim=(-0.45, 2.45),
        ylim=(-15, 3.8),
        yticks=[-15, -10, -5, 0],
        xticks=x,
        xticklabels=["Visits vs\nmean", "Meter vs\nmean", "Add visits\nto meter"],
        ylabel="Change in MAE (pp)",
    )
    ax = fig.add_axes([0.643, 0.150, 0.329, 0.227])
    d = data[data.panel.eq("c")].sort_values("lead")
    points(ax, d, d.lead, BLUE, "o")
    ax.axhline(0, color=GREY, lw=0.7, ls=(0, (3, 2)))
    ax.set(
        xlim=(-0.4, 15.2),
        ylim=(-0.09, 0.45),
        yticks=[0, 0.2, 0.4],
        xticks=d.lead,
        xlabel="Forecast lead (days)",
        ylabel="Change in site nCRPS (pp)",
    )
    fig.savefig(
        HERE / "context.pdf",
        metadata={"Title": "Forecast information in weather and activity", "CreationDate": None},
    )
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--from-csv",
        action="store_true",
        help="Render from the supplied aggregate context_source_data.csv.",
    )
    main(parser.parse_args().from_csv)
