"""Draw the main forecasting framework. --refresh-data rebuilds its anonymous example."""

import argparse
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from figure_style import INK, configure, panel

HERE = Path(__file__).resolve().parent
PAPER = HERE.parent
DATA = PAPER / "revision/framework_figure_data.csv"
BLUE, ORANGE = "#0072B2", "#B65010"


def extract():
    sys.path.insert(0, str(PAPER.parents[2] / "code/scripts/hospital_forecast"))
    from design import DATES, load, positions
    from engineered_scores import SitePanel
    from horizon_design import TZ, at_lead, path_for
    from horizon_weather import temperature

    out, keys, arrays = load("main")
    test = keys.loc[keys.split.eq("test")].reset_index(drop=True)
    mask = SitePanel(test, arrays).mask
    date = test.loc[test.scheduled, "day"].min()
    index = np.flatnonzero(test.day.eq(date) & test.n.eq(48) & (mask.sum(axis=1) == 48))
    k = at_lead(test.iloc[index], arrays, 1)
    assert k["last"].nunique() == k.issue.nunique() == 1
    clock = pd.to_datetime(arrays["utc"], unit="ns", utc=True).tz_convert(TZ)
    midnight = date.tz_localize(TZ)
    past = np.flatnonzero(
        (clock.asi8 >= midnight.value - 72 * 3_600_000_000_000)
        & (clock.asi8 < k.issue.iloc[0].value)
    )
    assert past[-1] == k["last"].iloc[0]
    js = k.j.to_numpy()
    complete = np.isfinite(arrays["y"][np.ix_(past, js)]).all(axis=0)
    k, js, index = k.iloc[complete], js[complete], index[complete]
    localday = clock.tz_localize(None).normalize()
    trained = (localday >= DATES["main"][0]) & (localday <= DATES["main"][1])
    scale = np.nanmean(arrays["y"][trained], axis=0, dtype=np.float64)[js]
    halfhours = positions(k)[0][:, :48]
    temperatures = temperature(k, arrays, 1)[:, :48]
    assert len(k) >= 10 and np.isfinite(temperatures).all() and (scale > 0).all()
    slots = np.arange(48) / 2
    issue = k.issue.iloc[0]
    rows = []

    def store(series, hours, values, units):
        for hour, value in zip(hours, values, strict=True):
            rows.append((date.date(), issue.isoformat(), len(js), hour, series, value, units))

    unit = "% of site training mean"
    store(
        "History",
        (clock.asi8[past] - midnight.value) / 3_600_000_000_000,
        100 * (arrays["y"][np.ix_(past, js)] / scale).mean(axis=1),
        unit,
    )
    store(
        "Observed",
        slots,
        100 * (arrays["y"][halfhours, js[:, None]] / scale[:, None]).mean(axis=0),
        unit,
    )
    store("Issued temperature", slots, temperatures.mean(axis=0), "deg C")
    for model, series in [
        ("chronos2_load", "Chronos"),
        ("lgb_q_calendar", "Calendar tree"),
        ("lgb_q_weather", "Weather tree"),
    ]:
        q = np.load(path_for(out, model, 1), mmap_mode="r")
        levels = [(6, "median")]
        if model == "chronos2_load":
            levels += [(1, "p10"), (11, "p90")]
        for col, label in levels:
            values = q[index, :48, col]
            assert np.isfinite(values).all()
            store(f"{series} {label}", slots, 100 * (values / scale[:, None]).mean(axis=0), unit)
    return pd.DataFrame(
        rows, columns=["target_date", "issue", "sites", "relative_hour", "series", "value", "unit"]
    )


def draw(data):
    configure()
    fig = plt.figure(figsize=(180 / 25.4, 125 / 25.4))
    values = data.pivot(index="relative_hour", columns="series", values="value")
    target = pd.Timestamp(data.target_date.iloc[0]).tz_localize("Europe/London")
    issue = pd.Timestamp(data.issue.iloc[0])
    issue_hour = (issue.value - target.value) / 3_600_000_000_000
    day = values.loc[values.Observed.notna()]

    panel(fig, 0.008, 0.961, "a", "Day-ahead forecast")
    ax = fig.add_axes([0.092, 0.668, 0.409, 0.225])
    history = values.History.dropna()
    ax.plot(history.index, history, color=INK, lw=1.1)
    ax.fill_between(day.index, day["Chronos p10"], day["Chronos p90"], color=BLUE, alpha=0.19, lw=0)
    ax.plot(day.index, day["Chronos median"], color=BLUE, lw=1.3, label="Chronos-2")
    ax.plot(day.index, day.Observed, color=INK, lw=0.9, label="Observed")
    ax.axvline(issue_hour, color=INK, lw=0.7, ls=(0, (3, 2)))
    ax.text(issue_hour - 1.6, 135, "16:30 issue", ha="right")
    ax.set(
        xlim=(-72, 24),
        ylim=(46, 143),
        yticks=[60, 90, 120],
        ylabel="Import (% of site mean)",
        xticks=[-72, -48, -24, 0, 24],
        xticklabels=["29 May", "30", "31", "1 Jun", "2 Jun"],
    )
    ax.legend(
        loc="upper center",
        bbox_to_anchor=(0.50, -0.19),
        ncol=2,
        handlelength=1.7,
        columnspacing=1.45,
        borderaxespad=0,
    )

    panel(fig, 0.547, 0.961, "b", "Forecast pairs")
    pairs = fig.add_axes([0.563, 0.623, 0.417, 0.281])
    pairs.set(xlim=(0, 1), ylim=(0, 5))
    pairs.set_axis_off()
    pairs.text(0, 4.65, "Reference", va="top")
    pairs.text(0.50, 4.65, "Comparison", va="top")
    pairs.plot([0, 0.98], [3.96, 3.96], color="#949494", lw=0.65)
    for y, (ref, comp) in zip(
        [3.35, 2.40, 1.45, 0.50],
        [
            ("14-day lead", "7-, 3-, 2- or 1-day lead"),
            ("Load + calendar", "+ issued temperature"),
            ("Load + calendar", "+ visits and traffic"),
            ("Own-site correction", "+ nearby meters"),
        ],
        strict=True,
    ):
        pairs.text(0, y, ref, va="center")
        pairs.text(0.50, y, comp, va="center")

    panel(fig, 0.008, 0.496, "c", "Issued weather and site import")
    # The temperature and both demand models use the same local half-hours.
    wx = fig.add_axes([0.092, 0.320, 0.409, 0.116])
    wx.plot(day.index, day["Issued temperature"], color=INK, lw=1.1)
    wx.set(xlim=(0, 24), ylim=(12, 19), yticks=[13, 17], ylabel="Air (°C)")
    wx.tick_params(axis="x", bottom=False, labelbottom=False)
    wx.spines["bottom"].set_visible(False)
    ax2 = fig.add_axes([0.092, 0.112, 0.409, 0.167], sharex=wx)
    ax2.plot(day.index, day["Observed"], color=INK, lw=0.9, label="Observed")
    ax2.plot(
        day.index,
        day["Calendar tree median"],
        color=ORANGE,
        lw=1.15,
        ls=(0, (3, 2)),
        label="Calendar",
    )
    ax2.plot(day.index, day["Weather tree median"], color=BLUE, lw=1.1, label="+ weather")
    ax2.set(
        ylim=(58, 79),
        yticks=[60, 68, 76],
        ylabel="Import (%)",
        xlabel="Local time on 1 June",
        xticks=[0, 6, 12, 18, 24],
        xticklabels=["00", "06", "12", "18", "24"],
    )
    ax2.legend(
        loc="lower center",
        bbox_to_anchor=(0.50, -0.64),
        ncol=3,
        handlelength=1.35,
        handletextpad=0.4,
        columnspacing=0.8,
        borderaxespad=0,
    )

    panel(fig, 0.547, 0.496, "d", "Coincident trust peak")
    # A three-interval illustration makes the order of summation and maximisation visible.
    peak = fig.add_axes([0.632, 0.112, 0.339, 0.303])
    first = np.array([3, 5, 2])
    second = np.array([4, 1, 3])
    x = np.arange(3)
    peak.bar(x, first, width=0.53, color="#5E88A0")
    peak.bar(x, second, width=0.53, bottom=first, color="#C9D7DE")
    peak.text(2, 1, "Site A", color="white", ha="center", va="center")
    peak.text(2, 3.5, "Site B", ha="center", va="center")
    peak.annotate(
        "Peak = 7",
        xy=(0, 7),
        xytext=(0.48, 7.7),
        arrowprops={"arrowstyle": "-", "color": INK, "lw": 0.6},
        va="center",
    )
    peak.set(
        xlim=(-0.48, 2.51),
        ylim=(0, 8.5),
        yticks=[0, 2, 4, 6, 8],
        xticks=x,
        xticklabels=["08:00", "08:30", "09:00"],
        ylabel="Half-hourly import (kWh)",
        xlabel="Local time (illustrative path)",
    )
    fig.savefig(
        HERE / "forecast_framework.pdf",
        metadata={"Title": "Forecast design and paired information tests"},
    )
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--refresh-data", action="store_true", help="read the controlled project archives"
    )
    args = parser.parse_args()
    if args.refresh_data:
        extract().to_csv(DATA, index=False, float_format="%.8g")
    draw(pd.read_csv(DATA))
