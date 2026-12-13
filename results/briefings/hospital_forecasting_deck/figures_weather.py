"""Weather section: the ECMWF ensemble, its calibration (EMOS and ECC), how temperature enters
the tree model, and the score change on colder, warmer, cold and hot forecast days.

Reads the outputs of ``code/scripts/weather/ensemble_calibration.py`` (stages ``fit`` and
``days``) and the weather coverage table of the main study. Writes
``figures/weather_ensemble.pdf``, ``weather_calibration.pdf``, ``weather_use.pdf``,
``weather_days.pdf`` and the slide values in ``weather_values.tex``.
"""

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT / "code/scripts/deck"))
import _deck as style  # noqa: E402

DATA = ROOT / "results/experiments/weather_calibration"
COVERAGE = ROOT / "results/experiments/hospital_forecast/main/horizons/weather_coverage.csv"
WIDTH, HEIGHT = 145.6, 52.6
HEAT, COOL = 15.5, 18.0
#: The 00 UTC run starts at 01:00 local time (BST) on the example day.
LOCAL_OFFSET = 1


def new_figure():
    style.setup()
    return plt.figure(figsize=(WIDTH * style.MM, HEIGHT * style.MM))


def save(fig, name, title):
    fig.savefig(HERE / f"figures/{name}.pdf", metadata={"Title": title, "CreationDate": None})
    plt.close(fig)


def heading(fig, x, text):
    fig.text(x, 0.973, text, va="top", weight="bold")


def day_ticks(ax):
    ax.set_xticks([0, 12, 24, 36, 48], ["Tue 00:00", "12:00", "Wed 00:00", "12:00", "Thu 00:00"])


def ensemble_figure(example, spread):
    fig = new_figure()
    left = fig.add_axes([0.085, 0.30, 0.50, 0.55])
    right = fig.add_axes([0.70, 0.30, 0.285, 0.55])
    heading(fig, 0.085, "One ensemble run at one site: 51 temperature forecasts")
    heading(fig, 0.70, "Spread and error, test period")

    hours = example["steps"] + LOCAL_OFFSET
    left.axvspan(24, 48, color=style.SHELL, lw=0, zorder=0)
    left.text(
        36,
        1.015,
        "Target day",
        transform=left.get_xaxis_transform(),
        ha="center",
        va="bottom",
        fontsize=6.0,
        color=style.ASH,
    )
    left.axvline(16.5, color=style.ASH, lw=0.7, ls=(0, (3, 2)), zorder=1)
    left.text(
        16.5,
        1.015,
        "Issue 16:30",
        transform=left.get_xaxis_transform(),
        ha="center",
        va="bottom",
        fontsize=6.0,
        color=style.ASH,
    )
    raw = example["raw"]
    for member in range(1, raw.shape[1]):
        left.plot(hours, raw[:, member], color=style.LIGHT_BLUE, lw=0.35, alpha=0.8, zorder=2)
    left.plot(hours, raw[:, 0], color=style.BLUE, lw=1.0, zorder=3)
    local = example["hours"] + LOCAL_OFFSET
    left.plot(local, example["era5"], color=style.CHARCOAL, lw=0.8, ls=(0, (1.5, 1.2)), zorder=4)
    left.scatter(local, example["station"], s=3.5, color=style.CHARCOAL, zorder=5, lw=0)
    day_ticks(left)
    left.set(xlim=(0, 49), ylabel="Temperature (°C)")
    left.grid(axis="y")
    left.legend(
        [
            Line2D([], [], color=style.LIGHT_BLUE, lw=0.8),
            Line2D([], [], color=style.BLUE, lw=1.0),
            Line2D([], [], color=style.CHARCOAL, lw=0.8, ls=(0, (1.5, 1.2))),
            Line2D([], [], color=style.CHARCOAL, marker="o", ms=2.2, lw=0),
        ],
        ["50 perturbed members", "Control member", "ERA5 reanalysis", "Station reading"],
        loc="upper center",
        bbox_to_anchor=(0.5, -0.20),
        ncol=4,
        fontsize=6.0,
        handlelength=1.4,
        columnspacing=1.2,
    )

    right.axvspan(24, 48, color=style.SHELL, lw=0, zorder=0)
    right.text(
        36,
        1.015,
        "Target day",
        transform=right.get_xaxis_transform(),
        ha="center",
        va="bottom",
        fontsize=6.0,
        color=style.ASH,
    )
    right.plot(spread.step, spread.spread_c, color=style.BLUE, marker="o", ms=2.6, lw=1.1)
    right.plot(spread.step, spread.rmse_c, color=style.CHARCOAL, marker="s", ms=2.6, lw=1.1)
    right.text(1, 1.06, "Error of the member mean", fontsize=6.0, color=style.CHARCOAL, va="bottom")
    right.text(1, 0.40, "Spread of the members", fontsize=6.0, color=style.BLUE, va="top")
    right.set(
        xlim=(-2, 50),
        xticks=[0, 12, 24, 36, 48],
        ylim=(0, 1.2),
        xlabel="Hours after the run starts",
        ylabel="Temperature (°C)",
    )
    right.grid(axis="y")
    save(fig, "weather_ensemble", "The ECMWF temperature ensemble at one site")


def calibration_figure(example, histograms, scores):
    fig = new_figure()
    ranks = fig.add_axes([0.068, 0.30, 0.25, 0.58])
    crps = fig.add_axes([0.405, 0.30, 0.20, 0.58])
    paths = fig.add_axes([0.705, 0.30, 0.285, 0.58])
    heading(fig, 0.068, "Rank of ERA5 among 51 members")
    heading(fig, 0.405, "CRPS on the target day")
    heading(fig, 0.705, "ECC keeps the order of the members")

    table = histograms[histograms.step.eq("all")].pivot(
        index="rank", columns="method", values="count"
    )
    groups = np.arange(len(table)) // 4  # 52 ranks in 13 groups of four
    shares = 100 * table.groupby(groups).sum() / table.sum()
    x = np.arange(len(shares))
    ranks.bar(x - 0.2, shares.raw, width=0.4, color=style.BLUE, lw=0)
    ranks.bar(x + 0.2, shares.ecc, width=0.4, color=style.TEAL, lw=0)
    ranks.axhline(100 / len(shares), color=style.ASH, lw=0.7, ls=(0, (3, 2)))
    ranks.set(
        xticks=[0, len(shares) - 1],
        xlim=(-0.7, len(shares) - 0.3),
        ylabel="Share of values (%)",
        xlabel="ERA5 rank (13 groups)",
    )
    ranks.set_xticklabels(["Lowest", "Highest"])
    ranks.grid(axis="y")

    rows = scores[(scores.lag_days == 2) & (scores.step != "all")].copy()
    rows["step"] = rows.step.astype(int)
    for method, colour, marker in [("raw", style.BLUE, "o"), ("ecc", style.TEXT_TEAL, "s")]:
        part = rows[rows.method.eq(method)].sort_values("step")
        crps.plot(part.step, part.crps_c, color=colour, marker=marker, ms=2.8, lw=1.1)
    crps.set(
        xticks=[24, 30, 36, 42, 48],
        xlim=(22, 50),
        ylim=(0, 0.7),
        xlabel="Hours after the run starts",
        ylabel="CRPS (°C)",
    )
    crps.grid(axis="y")

    steps = example["target_steps"] + LOCAL_OFFSET
    raw = example["raw"][4:9]
    calibrated = example["calibrated"]
    top = int(np.argmax(raw[0]))
    for member in range(raw.shape[1]):
        paths.plot(steps, raw[:, member], color=style.LIGHT_BLUE, lw=0.35, alpha=0.9)
        paths.plot(steps, calibrated[:, member], color=style.TEAL, lw=0.35, alpha=0.45)
    paths.plot(steps, raw[:, top], color=style.BLUE, lw=1.1)
    paths.plot(steps, calibrated[:, top], color=style.TEXT_TEAL, lw=1.1)
    era5 = example["era5"][example["target_steps"]]
    paths.scatter(steps, era5, s=7, color=style.CHARCOAL, zorder=5, lw=0)
    paths.set(
        xticks=[25, 31, 37, 43, 49],
        xlim=(24, 50),
        ylabel="Temperature (°C)",
        xlabel="Local time, target day",
    )
    paths.set_xticklabels(["01:00", "07:00", "13:00", "19:00", "01:00"])
    paths.grid(axis="y")

    fig.legend(
        [
            Patch(color=style.BLUE),
            Patch(color=style.TEAL),
            Line2D([], [], color=style.ASH, lw=0.7, ls=(0, (3, 2))),
            Line2D([], [], color=style.CHARCOAL, marker="o", ms=2.6, lw=0),
            Line2D([], [], color=style.CHARCOAL, lw=1.1),
        ],
        [
            "Raw ensemble",
            "After EMOS and ECC",
            "Equal shares",
            "ERA5 value",
            "Thick lines: one member",
        ],
        loc="lower center",
        bbox_to_anchor=(0.5, 0.0),
        ncol=5,
        fontsize=6.0,
        handlelength=1.4,
        columnspacing=1.4,
    )
    save(fig, "weather_calibration", "EMOS calibration and ECC for the temperature ensemble")


def use_figure(example, coverage):
    fig = new_figure()
    curve = fig.add_axes([0.075, 0.30, 0.235, 0.58])
    day = fig.add_axes([0.395, 0.30, 0.29, 0.58])
    bars = fig.add_axes([0.785, 0.30, 0.20, 0.58])
    heading(fig, 0.075, "Heating and cooling inputs")
    heading(fig, 0.395, "One target day, issued 16:30 the day before")
    heading(fig, 0.745, "Weather coverage (%)")

    t = np.linspace(-5, 30, 351)
    curve.plot(t, np.maximum(HEAT - t, 0), color=style.BLUE, lw=1.2)
    curve.plot(t, np.maximum(t - COOL, 0), color=style.TEXT_ORANGE, lw=1.2)
    curve.text(5.5, 12.0, "Heating", color=style.BLUE, fontsize=6.3, va="bottom")
    curve.text(
        29.5, 12.8, "Cooling", color=style.TEXT_ORANGE, fontsize=6.3, ha="right", va="bottom"
    )
    for base, label, align in [(HEAT, "15.5 °C", "right"), (COOL, "18 °C", "left")]:
        curve.axvline(base, color=style.ASH, lw=0.6, ls=(0, (2, 2)))
        curve.text(
            base + (-0.6 if align == "right" else 0.6),
            20.5,
            label,
            ha=align,
            va="top",
            fontsize=5.8,
            color=style.ASH,
        )
    curve.set(
        xlim=(-5, 30),
        ylim=(0, 21),
        xticks=[-5, 0, 5, 10, 15, 20, 25, 30],
        xlabel="Forecast temperature (°C)",
        ylabel="Input value (°C)",
    )
    curve.set_xticklabels(["–5", "0", "5", "10", "15", "20", "25", "30"])
    curve.grid(axis="y")

    # Local half-hours of Wednesday 11 June 2025 (BST): hours after the 00 UTC run of Tuesday.
    control = example["control"]
    steps = np.arange(13) * 6
    local_steps = steps + LOCAL_OFFSET - 24  # local hour on the target day
    half = np.arange(48) / 2 + 0.25  # half-hour midpoints, local
    path = np.interp(half - LOCAL_OFFSET + 24, steps, control)
    day.axhline(HEAT, color=style.BLUE, lw=0.6, ls=(0, (2, 2)))
    day.axhline(COOL, color=style.TEXT_ORANGE, lw=0.6, ls=(0, (2, 2)))
    day.fill_between(
        half, path, HEAT, where=path < HEAT, color=style.LIGHT_BLUE, lw=0, interpolate=True
    )
    day.fill_between(
        half, path, COOL, where=path > COOL, color=style.ORANGE, alpha=0.45, lw=0, interpolate=True
    )
    day.plot(half, path, color=style.CHARCOAL, lw=1.0)
    keep = (local_steps >= -1) & (local_steps <= 25)
    day.scatter(local_steps[keep], control[keep], s=9, color=style.CHARCOAL, zorder=5, lw=0)
    day.set(
        xlim=(0, 24),
        xticks=[0, 6, 12, 18, 24],
        ylim=(11.5, 19.5),
        ylabel="Temperature (°C)",
    )
    day.set_xticklabels(["00:00", "06:00", "12:00", "18:00", "24:00"])
    day.legend(
        [
            Line2D([], [], color=style.CHARCOAL, marker="o", ms=2.6, lw=0),
            Line2D([], [], color=style.CHARCOAL, lw=1.0),
            Patch(color=style.LIGHT_BLUE),
            Patch(color=style.ORANGE, alpha=0.45),
        ],
        ["Six-hour step", "Half-hour value", "Heating input", "Cooling input"],
        loc="upper center",
        bbox_to_anchor=(0.5, -0.14),
        ncol=2,
        fontsize=5.9,
        handlelength=1.2,
        columnspacing=1.2,
    )

    leads = [1, 2, 3, 7, 14]
    share = 100 * coverage.set_index("issue_days_before_target").loc[leads, "coverage"]
    positions = np.arange(len(leads))
    bars.bar(positions, share, width=0.62, color=style.TEAL, lw=0)
    for x, value in zip(positions, share, strict=True):
        text = "0" if value == 0 else (f"{value:.0f}" if value >= 10 else f"{value:.1f}")
        bars.text(x, value + 2.5, text, ha="center", va="bottom", fontsize=6.0)
    bars.set(
        xticks=positions,
        ylim=(0, 115),
        yticks=[0, 50, 100],
        xlabel="Days ahead",
    )
    bars.set_xticklabels([str(n) for n in leads])
    bars.grid(axis="y")
    save(fig, "weather_use", "How the temperature forecast enters the tree model")


DAY_ROWS = {
    "change": [
        ("Colder by 3 °C or more", "Colder by 3 C or more", style.BLUE),
        ("Within 3 °C", "Within 3 C", style.ASH),
        ("Warmer by 3 °C or more", "Warmer by 3 C or more", style.TEXT_ORANGE),
    ],
    "level": [
        ("5 °C or less", "Daily mean 5 C or less", style.BLUE),
        ("5 to 18 °C", "Daily mean 5 to 18 C", style.ASH),
        ("18 °C or more", "Daily mean 18 C or more", style.TEXT_ORANGE),
    ],
}


def days_figure(days):
    fig = new_figure()
    axes = [fig.add_axes([0.25, 0.30, 0.225, 0.58]), fig.add_axes([0.755, 0.30, 0.225, 0.58])]
    heading(fig, 0.008, "Change from the mean forecast of the previous 7 days")
    heading(fig, 0.52, "Forecast daily mean temperature")
    table = days.set_index(["group", "lead"])
    for ax, key in zip(axes, ["change", "level"], strict=True):
        rows = DAY_ROWS[key]
        for i, (label, group, colour) in enumerate(rows):
            y = len(rows) - 1 - i
            for lead, offset, marker in [(1, 0.13, "o"), (2, -0.13, "s")]:
                r = table.loc[(group, lead)]
                ax.plot([r.change_lo, r.change_hi], [y + offset] * 2, color=colour, lw=0.9)
                ax.plot(r.change_pp, y + offset, marker=marker, ms=3.4, color=colour, lw=0)
            two = table.loc[(group, 2)]
            ax.text(
                -0.04,
                y + 0.12,
                label,
                transform=ax.get_yaxis_transform(),
                ha="right",
                va="center",
                fontsize=6.3,
                color=style.CHARCOAL,
            )
            ax.text(
                -0.04,
                y - 0.22,
                f"2 days: {two.share_readings_pct:.0f}% of readings,"
                f" {two.share_of_total_pct:.0f}% of gain",
                transform=ax.get_yaxis_transform(),
                ha="right",
                va="center",
                fontsize=5.6,
                color=style.ASH,
            )
        ax.axvline(0, color=style.ASH, lw=0.7, ls=(0, (3, 2)))
        ax.set(xlim=(-1.15, 0.3), ylim=(-0.6, 2.6), yticks=[], xticks=[-1.0, -0.5, 0.0])
        ax.set_xticklabels(["–1.0", "–0.5", "0"])
        ax.set_xlabel("Change in scaled CRPS (points)")
        ax.spines["left"].set_visible(False)
        ax.grid(axis="x")
    fig.legend(
        [
            Line2D([], [], color=style.CHARCOAL, marker="o", ms=3.2, lw=0.9),
            Line2D([], [], color=style.CHARCOAL, marker="s", ms=3.2, lw=0.9),
        ],
        ["1 day ahead", "2 days ahead"],
        loc="lower center",
        bbox_to_anchor=(0.5, 0.0),
        ncol=2,
        fontsize=6.0,
        handlelength=1.6,
        columnspacing=1.6,
    )
    save(fig, "weather_days", "Weather inputs on colder, warmer, cold and hot forecast days")


def values(scores, paired, check, spread, days, protocol, coverage):
    main = scores[(scores.lag_days == 2) & (scores.step == "all")].set_index("method")
    pairs = paired[(paired.step == "all")].set_index(["truth", "method", "reference"])
    gain = pairs.loc[("era5", "ecc", "raw")]
    lag = pairs.loc[("era5_lag6", "ecc", "raw")]
    year = check[(check.period == "pretest_year") & (check.season == "all")].set_index(
        ["truth", "method"]
    )
    summer = check[(check.period == "test_jun_aug_2025") & (check.season == "all")].set_index(
        ["truth", "method"]
    )
    station = protocol["station_check"]
    step = spread.set_index("step")
    table = days.set_index(["group", "lead"])

    def f(x, digits=2):
        text = f"{x:.{digits}f}"
        if float(text) == 0:  # no minus sign on a value that rounds to zero
            text = text.lstrip("-")
        return text.replace("-", "$-$")

    def pos(x, digits=2):
        return f"{abs(x):.{digits}f}"

    v = {
        "WxSites": "77",
        "WxTargetDays": f"{int(main.loc['raw', 'target_days'])}",
        "WxWindow": f"{protocol['window_runs']}",
        "WxRawCrps": f(main.loc["raw", "crps_c"]),
        "WxCalCrps": f(main.loc["ecc", "crps_c"]),
        "WxGain": pos(gain.change_crps_c, 3),
        "WxGainLo": pos(gain.hi, 3),
        "WxGainHi": pos(gain.lo, 3),
        "WxGainPct": f"{-100 * gain.change_crps_c / main.loc['raw', 'crps_c']:.0f}",
        "WxRawCover": f"{main.loc['raw', 'coverage80']:.0f}",
        "WxCalCover": f"{main.loc['ecc', 'coverage80']:.0f}",
        "WxGaussCover": f"{main.loc['emos', 'coverage80']:.0f}",
        "WxRawBias": f(main.loc["raw", "bias_c"]),
        "WxCalBias": f(main.loc["ecc", "bias_c"]),
        "WxRawSpread": f(main.loc["raw", "spread_c"]),
        "WxRawRmse": f(main.loc["raw", "rmse_c"]),
        "WxCalSpread": f(main.loc["ecc", "spread_c"]),
        "WxLagGain": pos(lag.change_crps_c, 3),
        "WxLagGainLo": pos(lag.hi, 3),
        "WxLagGainHi": pos(lag.lo, 3),
        "WxSpreadStart": f(step.loc[0, "spread_c"]),
        "WxSpreadEnd": f(step.loc[48, "spread_c"]),
        "WxRmseStart": f(step.loc[0, "rmse_c"]),
        "WxRmseEnd": f(step.loc[48, "rmse_c"]),
        "WxStationSites": f"{station['sites']}",
        "WxStations": f"{station['stations']}",
        "WxStationKm": f"{station['median_distance_km']:.0f}",
        "WxStationRaw": f(year.loc[("station", "raw"), "crps_c"]),
        "WxStationFit": f(year.loc[("station", "emos_station"), "crps_c"]),
        "WxStationGain": pos(year.loc[("station", "emos_station"), "change_vs_raw_c"], 3),
        "WxStationGainLo": pos(year.loc[("station", "emos_station"), "hi"], 3),
        "WxStationGainHi": pos(year.loc[("station", "emos_station"), "lo"], 3),
        "WxStationEraLoss": pos(year.loc[("station", "emos_era5"), "change_vs_raw_c"], 3),
        "WxStationEraLossLo": pos(year.loc[("station", "emos_era5"), "lo"], 3),
        "WxStationEraLossHi": pos(year.loc[("station", "emos_era5"), "hi"], 3),
        "WxStationRawCover": f"{year.loc[('station', 'raw'), 'coverage80']:.0f}",
        "WxStationFitCover": f"{year.loc[('station', 'emos_station'), 'coverage80']:.0f}",
        "WxSummerEraLoss": pos(summer.loc[("station", "emos_era5"), "change_vs_raw_c"], 3),
        "WxSummerStationGain": pos(summer.loc[("station", "emos_station"), "change_vs_raw_c"], 3),
        "WxHeatingShare": f"{protocol['control_inputs']['heating_active_pct']:.0f}",
        "WxCoolingShare": f"{protocol['control_inputs']['cooling_active_pct']:.0f}",
        "WxCoverThree": f"{100 * coverage.set_index('issue_days_before_target').loc[3, 'coverage']:.1f}",
    }
    for name, group in [
        ("Colder", "Colder by 3 C or more"),
        ("Stable", "Within 3 C"),
        ("Warmer", "Warmer by 3 C or more"),
        ("Cold", "Daily mean 5 C or less"),
        ("Mild", "Daily mean 5 to 18 C"),
        ("Hot", "Daily mean 18 C or more"),
    ]:
        for lead, word in [(1, "One"), (2, "Two")]:
            r = table.loc[(group, lead)]
            v[f"Wx{name}{word}"] = f(r.change_pp)
            v[f"Wx{name}{word}Lo"] = f(r.change_lo)
            v[f"Wx{name}{word}Hi"] = f(r.change_hi)
            v[f"Wx{name}{word}Readings"] = f"{r.share_readings_pct:.1f}"
            v[f"Wx{name}{word}Share"] = f(r.share_of_total_pct, 0)
    # Test dates behind the four outer classes (the middle classes have many more).
    outer = table.reset_index()
    outer = outer[~outer.group.isin(["Within 3 C", "Daily mean 5 to 18 C"])]
    v["WxOuterDatesMin"] = f"{outer.dates.min():.0f}"
    v["WxOuterDatesMax"] = f"{outer.dates.max():.0f}"
    two = table.xs(2, level="lead").iloc[0]
    one = table.xs(1, level="lead").iloc[0]
    v["WxTotalTwo"] = f(two.total_change_pp, 3)
    v["WxTotalTwoLo"] = f(two.total_lo, 3)
    v["WxTotalTwoHi"] = f(two.total_hi, 3)
    v["WxTotalOne"] = f(one.total_change_pp, 3)
    v["WxTotalOneLo"] = f(one.total_lo, 3)
    v["WxTotalOneHi"] = f(one.total_hi, 3)
    text = "".join(f"\\newcommand{{\\{k}}}{{{x}}}\n" for k, x in v.items())
    (HERE / "weather_values.tex").write_text(
        "% Written by figures_weather.py from results/experiments/weather_calibration.\n" + text
    )
    return v


def main():
    example = np.load(DATA / "example.npz")
    scores = pd.read_csv(DATA / "scores.csv")
    paired = pd.read_csv(DATA / "paired.csv")
    check = pd.read_csv(DATA / "reference_check.csv")
    spread = pd.read_csv(DATA / "spread_by_step.csv")
    histograms = pd.read_csv(DATA / "rank_histograms.csv")
    days = pd.read_csv(DATA / "weather_days.csv")
    protocol = json.loads((DATA / "protocol.json").read_text())
    coverage = pd.read_csv(COVERAGE).query("split == 'scheduled_test'")
    assert scores.query("lag_days == 2 and step == 'all'").sites.eq(77).all()
    assert days.draws.eq(3999).all() and days.blocks.eq(25).all()
    ensemble_figure(example, spread)
    calibration_figure(example, histograms, scores)
    use_figure(example, coverage)
    days_figure(days)
    for key, value in values(scores, paired, check, spread, days, protocol, coverage).items():
        print(key, value)


if __name__ == "__main__":
    main()
