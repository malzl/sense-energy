"""Figures for the plant-and-tariffs driver thread: CHP, prices, Triads, red band, register.

drivers_plant_explain  a: daily import at one CHP site around a step, with the plant-on
                       baseline and the step threshold; b: the first day of that step,
                       half-hourly reading and the Chronos-3 Large forecast one day ahead
drivers_plant_steps    a: step size as a share of the CHP's electrical capacity; b: error of the
                       Chronos-3 Large median by day of the step, leads 1 and 2, whole-trust
                       95% intervals
drivers_plant_tests    a: spark spread and daily import; b: dip on Triad days; c: red-band
                       window error of Chronos-3 Large on winter weekdays

Values in drivers_plant_values.tex (macros \\Dp...). Numbers come from the scripts in
code/scripts/drivers/plant/ (results in results/experiments/drivers/plant/); this script only
reads them. Error convention: reading minus median forecast, in % of the reading; above zero,
the forecast was too low. The plotted numbers go to figures/drivers_plant_*_data.csv.
"""

import os

for _name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_name, "1")

import json  # noqa: E402
import sys  # noqa: E402
from pathlib import Path  # noqa: E402

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.dates as mdates  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import figures_explain_benchmark as fx  # noqa: E402

style = fx.style
RESULTS = fx.ROOT / "results/experiments/drivers/plant"
VALUES = {}
READING, FORECAST, BAND = style.CHARCOAL, style.BLUE, style.LIGHT_BLUE
LEAD1, LEAD2 = style.BLUE, style.TEXT_ORANGE
CHP, NON, RED = style.TEXT_ORANGE, style.ASH, style.PURPLE
STEP = style.YELLOW
MINUS = fx.MINUS


def value(name, text):
    assert name.isalpha(), name
    VALUES["Dp" + name] = text


def tex_signed(x, digits=1):
    x = round(float(x), digits) + 0.0
    return f"{x:+.{digits}f}".replace("-", "$-$")


def tex(x, digits=1):
    x = round(float(x), digits) + 0.0
    return f"{x:.{digits}f}".replace("-", "$-$")


def triple(name, t, digits=1, signed=True):
    f = tex_signed if signed else tex
    value(name, f(t[0], digits))
    value(name + "Lo", f(t[1], digits))
    value(name + "Hi", f(t[2], digits))


def interval(ax, y, t, colour, size=10):
    ax.plot([t[1], t[2]], [y, y], color=colour, lw=1.0, solid_capstyle="butt")
    ax.scatter(t[0], y, s=size, color=colour, zorder=3, lw=0)


def save_data(name, frame):
    frame.to_csv(HERE / f"figures/{name}_data.csv", index=False)


# ------------------------------------------------------------------------------------------
# Explainer
# ------------------------------------------------------------------------------------------


def explain():
    daily = pd.read_csv(RESULTS / "h2_step_example_daily.csv", parse_dates=["date"])
    half = pd.read_csv(RESULTS / "h2_step_example_day.csv")
    fig = fx.new_figure()

    ax = fig.add_axes([0.075, 0.24, 0.38, 0.62])
    step = daily[daily.in_step]
    ax.axvspan(
        step.date.min() - pd.Timedelta(hours=12),
        step.date.max() + pd.Timedelta(hours=12),
        color=STEP,
        alpha=0.25,
        lw=0,
    )
    ax.plot(daily.date, daily.kw, color=READING, lw=1.0, label="daily mean import")
    ax.plot(
        daily.date,
        daily.baseline_kw,
        color=style.ASH,
        lw=0.8,
        ls=(0, (2, 1.5)),
        label="plant-on level",
    )
    ax.plot(
        daily.date,
        daily.threshold_kw,
        color=CHP,
        lw=0.8,
        ls=(0, (1, 1.2)),
        label="threshold",
    )
    ax.set_ylim(0, None)
    ax.set_ylabel("Import, weekday-adjusted (kW)")
    ax.xaxis.set_major_locator(mdates.MonthLocator())
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%b %Y"))
    ax.grid(axis="y")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.13), ncol=3, fontsize=5.8)
    fx.heading(fig, 0.005, "a   Daily import at one CHP site; shaded: step days")

    ax = fig.add_axes([0.585, 0.24, 0.38, 0.62])
    # rows are in slot order; in summer time the panel's day starts at 23:00 the evening
    # before (design.py converts the stored local stamps), so leading late-evening slots belong
    # to the day before and are left out of a midnight-to-midnight axis
    early = (half.hour.to_numpy() >= 22) & (np.arange(len(half)) < 4)
    half = half[~early]
    h = half.hour.to_numpy() + 0.25
    ax.fill_between(h, half.q10_kw, half.q90_kw, color=BAND, alpha=0.45, lw=0, label="80% interval")
    ax.plot(h, half.median_kw, color=FORECAST, lw=1.1, label="median forecast")
    ax.plot(h, half.reading_kw, color=READING, lw=1.1, label="reading")
    fx.hour_axis(ax)
    ax.set_ylim(0, None)
    ax.set_ylabel("Import (kW)")
    ax.set_xlabel("Hour of the first step day")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.27), ncol=3, fontsize=5.8)
    fx.heading(fig, 0.51, "b   Chronos-3 Large, one day ahead, on the first step day")
    fx.save(fig, "drivers_plant_explain", "CHP steps in grid import: detection and forecast")
    save_data("drivers_plant_explain_a", daily)
    save_data("drivers_plant_explain_b", half)

    cap = float(daily.capacity_kw.iloc[0])
    value("ExCapacity", f"{cap:,.0f}")
    value("ExDays", f"{len(step)}")
    first = half.assign(miss=half.reading_kw - half.median_kw)
    value("ExMiss", f"{100 * first.miss.sum() / half.reading_kw.sum():.0f}")


# ------------------------------------------------------------------------------------------
# Steps and the forecasts
# ------------------------------------------------------------------------------------------


def steps(s):
    events = pd.read_csv(RESULTS / "h2_step_events.csv")
    ab = events[events.rule == "absolute"]
    tab = pd.read_csv(RESULTS / "h2_step_forecast_summary.csv")
    fig = fx.new_figure()

    ax = fig.add_axes([0.075, 0.24, 0.38, 0.62])
    bins = np.arange(0.5, 2.01, 0.1)
    share = ab.step_to_capacity.clip(upper=1.999)
    counts, edges, _ = ax.hist(share, bins=bins, color=CHP, alpha=0.85, lw=0.3, ec="white")
    ax.set_xlabel("Step ÷ CHP electrical capacity (2024/25)")
    ax.set_ylabel("Steps")
    ax.set_xlim(0.5, 2.0)
    ax.grid(axis="y")
    fx.heading(fig, 0.005, "a   Size of the steps at CHP sites")
    fx.note(
        fig, 0.075, 0.905, "at least 2 days at half the capacity or more; last bin: 1.9 or more"
    )
    save_data(
        "drivers_plant_steps_a",
        pd.DataFrame({"left": edges[:-1], "right": edges[1:], "steps": counts}),
    )

    ax = fig.add_axes([0.585, 0.24, 0.38, 0.62])
    classes = ["no step", "day 1", "day 2", "day 3 or later", "day after"]
    labels = ["No step", "Day 1", "Day 2", "Day 3+", "Day after"]
    for lead, colour, dx in ((1, LEAD1, -0.12), (2, LEAD2, 0.12)):
        part = tab[tab.lead == lead].set_index("class").loc[classes]
        x = np.arange(len(classes)) + dx
        ax.vlines(x, part.lo, part.hi, color=colour, lw=1.0)
        ax.scatter(
            x,
            part["mean"],
            s=10,
            color=colour,
            zorder=3,
            lw=0,
            label=f"{lead} day{'s' if lead > 1 else ''} ahead",
        )
    ax.axhline(0, color=style.ASH, lw=0.6)
    ax.set_xticks(range(len(classes)), labels)
    ax.set_ylabel("Error (% of the reading)")
    ax.grid(axis="y")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.13), ncol=2, fontsize=5.8)
    fx.heading(fig, 0.51, "b   Chronos-3 Large error by day of the step")
    fx.note(fig, 0.585, 0.905, "above zero: forecast too low; whole-trust 95% intervals")
    fx.save(fig, "drivers_plant_steps", "CHP steps and the Chronos-3 Large forecast")
    save_data("drivers_plant_steps_b", tab)

    h = s["h2_steps"]
    a, r, f = h["absolute_rule"], h["relative_rule"], h["forecast"]
    value("StepSites", f"{a['sites']}")
    value("StepSitesWith", f"{a['sites_with_events']}")
    value("StepEvents", f"{a['events']}")
    value("StepRate", tex(a["events_per_site_year"]))
    value("StepMedianDays", f"{a['median_days']:.0f}")
    value("StepLongShare", f"{100 * a['share_7_days_or_more']:.0f}")
    value("StepCap", f"{100 * a['median_step_to_capacity']:.0f}")
    value("StepCapLo", f"{100 * a['q25_step_to_capacity']:.0f}")
    value("StepCapHi", f"{100 * a['q75_step_to_capacity']:.0f}")
    for season in ("winter", "spring", "summer", "autumn"):
        value(f"StepSeason{season.capitalize()}", f"{a['season_counts'].get(season, 0)}")
    triple("StepRateChp", r["chp_rate"], signed=False)
    triple("StepRateNon", r["non_chp_rate"], signed=False)
    triple("StepRatio", r["rate_ratio"], digits=1, signed=False)
    triple("StepRatioInpatient", r["rate_ratio_inpatient"], digits=1, signed=False)
    triple("StepRatioForty", r["rate_ratio_40pct"], digits=1, signed=False)
    value("StepChpSites", f"{r['chp_sites']}")
    value("StepNonSites", f"{r['non_chp_sites']}")
    t = tab.set_index(["lead", "class"])
    for lead, word in ((1, "One"), (2, "Two")):
        for cls, tag in (
            ("no step", "None"),
            ("day 1", "DayOne"),
            ("day 2", "DayTwo"),
            ("day 3 or later", "Late"),
            ("day after", "After"),
        ):
            r_ = t.loc[(lead, cls)]
            triple(f"Err{tag}Lead{word}", (r_["mean"], r_.lo, r_.hi))
        triple(f"EarlyLateLead{word}", f[f"early_minus_late_lead{lead}"])
    triple("EarlyLate", f["early_minus_late"])
    triple("EarlyLateAbs", f["early_minus_late_abs"])
    triple("After", f["after_minus_none"])
    value("ScoredEarly", f"{f['counts']['1']['days 1-2']}")
    value("ScoredLate", f"{f['counts']['1']['day 3 or later']}")
    value("ScoredAfter", f"{f['counts']['1']['day after']}")
    value("ScoredSites", f"{f['sites_in_panel']}")
    value("ScoredSitesWith", f"{f['sites_with_step_days']}")
    value("CoverNone", f"{100 * f['cover80_no_step'][0]:.0f}")
    value("CoverEarly", f"{100 * f['cover80_days_1_2'][0]:.0f}")
    value("CoverEarlyLo", f"{100 * f['cover80_days_1_2'][1]:.0f}")
    value("CoverEarlyHi", f"{100 * f['cover80_days_1_2'][2]:.0f}")
    value("CoverLate", f"{100 * f['cover80_day_3_or_later'][0]:.0f}")
    for lead, word in ((1, "One"), (2, "Two")):
        e = f[f"error_share_lead{lead}"]
        value(f"ShareChpLead{word}", f"{100 * e['chp_sites_error_share_days_1_2']:.0f}")
        value(f"SharePanelLead{word}", f"{100 * e['panel_error_share_days_1_2']:.0f}")
        value(f"ShareRowsLead{word}", tex(100 * e["chp_sites_row_share_days_1_2"]))
        value(f"ChpShareLead{word}", f"{100 * e['panel_error_share_chp_sites']:.0f}")


# ------------------------------------------------------------------------------------------
# Spark spread, Triads, red band
# ------------------------------------------------------------------------------------------


def tests(s):
    h1, h3, h4 = s["h1_spark"], s["h3_triads"], s["h4_red_band"]
    fig = fx.new_figure()
    rows = []

    # a: spark spread
    ax = fig.add_axes([0.125, 0.24, 0.195, 0.62])
    g = h1["groups"]
    items = [
        ("All CHP", h1["chp"], CHP),
        ("Price-following", g["price-following CHP"], CHP),
        ("Heat-led", g["heat-led CHP"], CHP),
        ("No CHP", h1["no_chp"], NON),
    ]
    for i, (label, t, colour) in enumerate(items):
        interval(ax, i, (t["pct"], t["lo"], t["hi"]), colour)
        rows.append({"panel": "a", "row": label, "est": t["pct"], "lo": t["lo"], "hi": t["hi"]})
    ax.axvline(0, color=style.ASH, lw=0.6)
    ax.set_yticks(range(len(items)), [i[0] for i in items])
    ax.set_ylim(len(items) - 0.5, -0.5)
    ax.set_xlabel("Change for each £10/MWh (%)")
    ax.grid(axis="x")
    fx.heading(fig, 0.005, "a   Spark spread and daily import")

    # b: Triad dip, 16:00-19:00
    ax = fig.add_axes([0.47, 0.24, 0.19, 0.62])
    items = [
        ("All CHP", "eve_chp", CHP),
        ("Red-band CHP", "eve_redband", RED),
        ("No CHP", "eve_non", NON),
    ]
    for i, (label, key, colour) in enumerate(items):
        t = h3["triad_all"][key]
        interval(ax, i - 0.13, t, colour)
        n = h3["near_peak_all"][key]
        ax.plot([n[1], n[2]], [i + 0.13] * 2, color=colour, lw=1.0, alpha=0.45)
        ax.scatter(n[0], i + 0.13, s=10, facecolor="white", edgecolor=colour, lw=0.7, zorder=3)
        rows.append({"panel": "b", "row": label + ", Triad", "est": t[0], "lo": t[1], "hi": t[2]})
        rows.append(
            {"panel": "b", "row": label + ", near-peak", "est": n[0], "lo": n[1], "hi": n[2]}
        )
    ax.axvline(0, color=style.ASH, lw=0.6)
    ax.set_yticks(range(len(items)), [i[0] for i in items])
    ax.set_ylim(len(items) - 0.5, -0.5)
    ax.set_xlabel("16–19 h dip against usual (%)")
    ax.grid(axis="x")
    fx.heading(fig, 0.35, "b   Triad days; open: near-peak days")

    # c: red-band window error, winter weekdays
    ax = fig.add_axes([0.80, 0.24, 0.175, 0.62])
    items = [("Red-band CHP", "a", RED), ("No CHP", "b", NON)]
    for i, (label, key, colour) in enumerate(items):
        for lead, dy, marker_face in ((1, -0.13, colour), (2, 0.13, "white")):
            t = h4[f"lead{lead}_winter_err_specific"][key]
            ax.plot([t[1], t[2]], [i + dy] * 2, color=colour, lw=1.0)
            ax.scatter(
                t[0], i + dy, s=10, facecolor=marker_face, edgecolor=colour, lw=0.7, zorder=3
            )
            rows.append(
                {"panel": "c", "row": f"{label}, lead {lead}", "est": t[0], "lo": t[1], "hi": t[2]}
            )
    ax.axvline(0, color=style.ASH, lw=0.6)
    ax.set_yticks(range(len(items)), [i[0] for i in items])
    ax.set_ylim(len(items) - 0.5, -0.5)
    ax.set_xlabel("Window minus daytime (points)")
    ax.grid(axis="x")
    fx.heading(fig, 0.685, "c   Red-band error; open: 2 days ahead")
    fx.save(fig, "drivers_plant_tests", "Spark spread, Triads and red band")
    save_data("drivers_plant_tests", pd.DataFrame(rows))

    def put(name, t, digits=2):
        triple(name, (t["pct"], t["lo"], t["hi"]), digits)

    put("SparkChp", h1["chp"])
    put("SparkNon", h1["no_chp"])
    put("SparkDiff", h1["chp_minus_no_chp"])
    put("SparkPrice", h1["groups"]["price-following CHP"])
    put("SparkHeat", h1["groups"]["heat-led CHP"])
    put("SparkEarlyDiff", h1["split_difference"]["2022-12 to 2023-12"])
    put("SparkLateDiff", h1["split_difference"]["2024-01 to 2026-05"])
    put("SparkWeatherDiff", h1["weather_plus_difference"])
    put("SparkNoStepDiff", h1["no_step_days_difference"])
    put("SparkPowerChp", h1["power_chp"])
    put("SparkMonthChp", h1["monthly_chp"])
    put("SparkMonthNon", h1["monthly_non"])
    put("SparkLowEff", h1["eff030_chp"])
    put("SparkHighEff", h1["eff045_chp"])
    value("SparkSd", f"{h1['spark_sd_within_month']:.0f}")
    value("SparkMean", tex(h1["spark_mean"], 0))
    value("SparkSites", f"{h1['chp_sites']}")
    value("SparkNonSites", f"{h1['non_chp_sites']}")
    value("SparkDays", f"{h1['days']:,}")

    value("Triads", f"{h3['triads_in_record']}")
    value("NearPeakDays", f"{h3['near_peak_days']}")
    value("RedBandSitesAll", f"{h3['red_band_sites']}")
    for key, tag in (
        ("eve_chp", "TriadChp"),
        ("eve_non", "TriadNon"),
        ("eve_redband", "TriadRed"),
        ("eve_chp_minus_non", "TriadDiff"),
        ("eve_redband_minus_non", "TriadRedDiff"),
        ("sp_chp_minus_non", "TriadHalfDiff"),
    ):
        triple(tag, h3["triad_all"][key])
        triple("Near" + tag[5:], h3["near_peak_all"][key])
    triple("TriadOldDiff", h3["triad_2022_23"]["eve_chp_minus_non"])
    value("TriadOldSites", f"{h3['triad_2022_23']['sites_chp']}")
    triple("TriadNewDiff", h3["triad_2023_on"]["eve_chp_minus_non"])
    fc = h3["forecast"]
    value("TriadsTest", f"{len(fc['triads_in_test_period'])}")
    value("TriadsManifest", f"{len(fc['triads_in_manifest'])}")
    value("TriadsScored", f"{len(fc['triads_scored_large'])}")
    triple("TriadDenseDiff", fc["dense_eve_chp_minus_non"])
    triple("TriadDenseNon", fc["dense_eve_non"])

    value("RedSites", f"{h4['red_band_sites']}")
    value("RedNonSites", f"{h4['no_chp_sites']}")
    value("RedDates", f"{h4['lead1_winter_dates']}")
    value("RedSiteDays", f"{h4['lead1_winter_site_days_red_band']}")
    for lead, word in ((1, "One"), (2, "Two")):
        r = h4[f"lead{lead}_winter_err_specific"]
        triple(f"RedSpec{word}", r["a"])
        triple(f"RedSpecNon{word}", r["b"])
        triple(f"RedDiff{word}", r["a_minus_b"])
        triple(f"RedWindowDiff{word}", h4[f"lead{lead}_winter_err_eve"]["a_minus_b"])
        triple(f"RedAbsDiff{word}", h4[f"lead{lead}_winter_abs_eve"]["a_minus_b"])
        triple(f"RedSummerDiff{word}", h4[f"lead{lead}_other_err_specific"]["a_minus_b"])


def register(s):
    h5 = s["h5_ecr"]
    value("EcrRows", f"{h5['register_rows']:,}")
    value("EcrSites", f"{h5['nged_sites']}")
    value("EcrListed", f"{h5['nged_sites_listed']}")
    value("EcrMpan", f"{h5['matched_by_mpan_sites']}")
    value("EcrEricChp", f"{h5['eric_chp_nged_analysed']}")
    value("EcrChp", f"{h5['ecr_chp_nged_analysed']}")
    value("EcrUnknown", f"{h5['counts_sites_with']['unknown']}")
    value("EcrSolar", f"{h5['counts_sites_with']['solar']}")
    value("EcrSolarMw", tex(h5["capacity_mw"]["solar"], 2))
    value("EcrBattery", f"{h5['counts_sites_with']['battery']}")
    value("EcrStandby", f"{h5['counts_sites_with']['standby']}")
    value("EcrNearChp", f"{h5['exact_or_near_chp_at_eric_chp_sites']}")
    value("EcrInRecord", f"{h5['connections_in_record']}")
    value("EcrOutside", f"{h5['in_record_outside_placebo_band']}")


def write_values():
    lines = ["% Written by figures_drivers_plant.py; do not edit."]
    lines += [f"\\newcommand{{\\{k}}}{{{v}}}" for k, v in sorted(VALUES.items())]
    (HERE / "drivers_plant_values.tex").write_text("\n".join(lines) + "\n")
    print("wrote drivers_plant_values.tex with", len(VALUES), "values")


if __name__ == "__main__":
    summary = json.loads((RESULTS / "summary.json").read_text())
    explain()
    steps(summary)
    tests(summary)
    register(summary)
    write_values()
