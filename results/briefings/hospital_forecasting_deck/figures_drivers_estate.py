"""Estate changes and structural breaks: four hypotheses stated before the tests (drivers thread).

H1  Heat pumps. Sites at trusts with Public Sector Decarbonisation Scheme (PSDS) heat-pump
    projects import more in winter, and respond more steeply to cold, after the project than
    before, against sites at trusts without PSDS projects (difference in differences). PSDS
    gives funded years, not dates: a project counts as finished by 31 March of its last funded
    year. Second check: sites whose estates return reports new heat pumps.
H2  LED lighting. Sites whose LED coverage rose show a gradual decline (drift) in evening and
    night import rather than a step in the reporting year.
H3  Breaks. Level shifts in weather- and calendar-adjusted daily import (PELT, penalty
    calibrated on simulated series without a break) line up with dated estate events more
    often than random dates do.
H4  Forecasts after a break. One-day-ahead errors of Chronos-3 Large return to their
    pre-break size within about a week; the tree-based models behave the same way.

Analyses: code/scripts/drivers/estate/{psds_parse,h1_heat_pumps,h2_led,h3_breaks,
h4_recovery,h4_leads}.py, outputs in results/experiments/drivers/estate/. This script reads those
frozen tables only. Legends sit inside the axes where the data leave room: the deck's
fixed slide frame (fx.new_figure) leaves no space below the axis labels. Writes figures/drivers_estate_{explain,retrofits,breaks}.pdf, the plotted
data as results/experiments/drivers/estate/figure_data/*.csv, and drivers_estate_values.tex
(macros \\De...).
"""

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import figures_explain_benchmark as fx  # noqa: E402

style = fx.style
ROOT = HERE.parents[2]
RES = ROOT / "results/experiments/drivers/estate"
DATA = RES / "figure_data"
VALUES = {}
MINUS = "−"
LARGE, TREE, TREE_W = style.BLUE, style.TEXT_ORANGE, style.ORANGE
DAILY, NAIVE = style.TEAL, style.MID_GREY


def value(name, text):
    assert name.isalpha(), name
    VALUES["De" + name] = text


def tex_signed(x, digits=1):
    x = round(float(x), digits) + 0.0
    return f"{x:+.{digits}f}".replace("-", "$-$")


def tex(x, digits=1):
    x = round(float(x), digits) + 0.0
    return f"{x:.{digits}f}".replace("-", "$-$")


def load():
    j = lambda n: json.loads((RES / n).read_text())  # noqa: E731
    return {
        "h1": pd.read_csv(RES / "h1_effects.csv"),
        "h1s": j("h1_summary.json"),
        "h2": pd.read_csv(RES / "h2_shape.csv"),
        "h2p": pd.read_csv(RES / "h2_path.csv"),
        "h2s": j("h2_summary.json"),
        "h3": j("h3_summary.json"),
        "br": pd.read_csv(RES / "breaks.csv", parse_dates=["date"]),
        "h4": pd.read_csv(RES / "h4_bins.csv"),
        "h4s": j("h4_summary.json"),
        "h4l": j("h4_leads_summary.json"),
        "proj": pd.read_csv(RES / "psds_nhs_projects.csv"),
    }


# ------------------------------------------------------------------------------------------
# Figures
# ------------------------------------------------------------------------------------------


def explain(d):
    fig = fx.new_figure()
    h3, h4s = d["h3"], d["h4s"]
    blocks = [
        (
            "H1   Heat pumps",
            "Hypothesis: after a PSDS heat-pump\nproject, winter import rises and\nthe cold slope steepens.",
            "Data: PSDS lists, phases 1 to 4;\nwork done by 31 March of the last\nfunded year (assumed).",
            f"Test: difference in differences,\n{d['h1s']['effects'][0]['control_sites']} sites at trusts without PSDS\nprojects; check: estates returns.",
        ),
        (
            "H2   LED lighting",
            "Hypothesis: night and evening\nimport drift down as LED coverage\nrises, rather than in one step.",
            "Data: LED share of floor area,\nestates returns 2023/24 to 2025/26,\nfor each 10 points of change.",
            f"Test: step and drift in one model,\n{int(d['h2']['sites'].iloc[0])} sites without CHP; check:\ndoses reshuffled 999 times.",
        ),
        (
            "H3   Breaks",
            "Hypothesis: level shifts in daily\nimport fall near dated estate\nevents more often than by chance.",
            "Data: daily import adjusted for\nweather and calendar; PSDS, returns,\nsolar dates, CHP changes.",
            f"Test: PELT on {h3['sites']} sites; penalty\ngives {100 * h3['false_break_share_at_beta']:.0f}% false breaks; check:\nthe same breaks at random dates.",
        ),
        (
            "H4   Forecasts after a break",
            "Hypothesis: one-day-ahead errors\nreturn to normal within a week\nof a level shift.",
            f"Data: {h4s['test_year_breaks']} breaks in the test year;\n{h4s['daily_breaks']} breaks with daily Chronos-2\nforecasts over the whole record.",
            "Test: share of the step not yet in\nthe forecast, by days since the\nbreak; check: weekly naive rule.",
        ),
    ]
    for i, (head, *lines) in enumerate(blocks):
        x = 0.005 + i * 0.25
        fig.text(x, 0.96, head, weight="bold", fontsize=6.9, va="top")
        y = 0.80
        for text in lines:
            fig.text(x, y, text, fontsize=6.0, va="top", linespacing=1.35)
            y -= 0.255
    fx.save(fig, "drivers_estate_explain", "Four estate hypotheses")


H1_ROWS = [
    ("PSDS trust level", "PSDS trusts, all sites"),
    ("PSDS named sites", "PSDS sites named"),
    ("PSDS unnamed sites (placebo)", "PSDS trusts, other sites"),
    ("ERIC heat pumps added", "Returns: new heat pumps"),
]


def retrofits(d):
    fig = fx.new_figure()
    # a: heat pumps, winter import change against controls
    ax = fig.add_axes([0.205, 0.24, 0.255, 0.62])
    e = d["h1"].set_index("group")
    rows = []
    for i, (key, label) in enumerate(H1_ROWS):
        r = e.loc[key]
        y = len(H1_ROWS) - 1 - i
        color = NAIVE if "placebo" in key else (style.TEAL if key.startswith("ERIC") else LARGE)
        ax.errorbar(
            r.winter_import_pct,
            y,
            xerr=[
                [r.winter_import_pct - r.winter_import_lo],
                [r.winter_import_hi - r.winter_import_pct],
            ],
            fmt="o",
            ms=3.2,
            color=color,
            elinewidth=0.9,
            capsize=0,
        )
        ax.text(
            1.02,
            y,
            f"{int(r.treated_sites)} sites",
            transform=ax.get_yaxis_transform(),
            fontsize=5.8,
            color=style.ASH,
            va="center",
        )
        rows.append(
            dict(
                group=label,
                **r[
                    [
                        "winter_import_pct",
                        "winter_import_lo",
                        "winter_import_hi",
                        "treated_sites",
                        "treated_trusts",
                    ]
                ].to_dict(),
            )
        )
    ax.axvline(0, color=style.ASH, lw=0.6, ls="--")
    ax.set_yticks(range(len(H1_ROWS)))
    ax.set_yticklabels([lab for _, lab in H1_ROWS][::-1])
    ax.set_ylim(-0.6, len(H1_ROWS) - 0.4)
    ax.set_xlabel("Winter import, after minus before,\nagainst controls (%)")
    ax.grid(axis="x")
    fx.heading(fig, 0.005, "a   Heat pumps: weather-normalised winter import")
    pd.DataFrame(rows).to_csv(DATA / "drivers_estate_retrofits_a_data.csv", index=False)

    # b: LED, quarterly path of the 2024/25 dose by band
    ax = fig.add_axes([0.63, 0.24, 0.35, 0.62])
    p = d["h2p"].copy()
    q = pd.PeriodIndex(p.quarter, freq="Q")
    p["x"] = q.year + (q.quarter - 1) / 4 + 0.125
    for band, color, label in (
        ("night", LARGE, "night 00–05"),
        ("evening", style.TEXT_ORANGE, "evening 18–23"),
        ("day", NAIVE, "day 08–17"),
    ):
        g = p[p.band.eq(band)].sort_values("x")
        ax.plot(g.x, 100 * g.Estimate, color=color, lw=1.2 if band != "day" else 0.9, label=label)
        ax.fill_between(g.x, 100 * g["2.5%"], 100 * g["97.5%"], color=color, alpha=0.18, lw=0)
    ax.axhline(0, color=style.ASH, lw=0.6, ls="--")
    ax.axvspan(2024.25, 2025.25, color=style.STONE, alpha=0.45, lw=0)
    ax.set_xlabel("Quarter; shaded: the year the change is reported")
    ax.set_ylabel("Import for each 10 points\nmore LED, against before (%)")
    ax.set_xticks([2024.5, 2025, 2025.5, 2026, 2026.5])
    ax.set_xticklabels(["Jul 24", "Jan 25", "Jul 25", "Jan 26", "Jul 26"])
    ax.set_xlim(2024.2, 2026.55)
    ax.grid(axis="y")
    # legend inside: the fixed slide frame leaves no room below the axis label
    ax.legend(loc="lower left", ncol=1, frameon=False, fontsize=5.8)
    fx.heading(fig, 0.53, "b   LED: import path of sites whose coverage rose")
    p.to_csv(DATA / "drivers_estate_retrofits_b_data.csv", index=False)
    fx.save(fig, "drivers_estate_retrofits", "Heat pumps, LED and import")


def breaks(d):
    fig = fx.new_figure()
    h3 = d["h3"]
    # a: matched share against random dates
    ax = fig.add_axes([0.175, 0.24, 0.27, 0.62])
    rows = [
        (
            "All breaks, any cause",
            h3["matched_share"],
            h3["matched_share_ci"],
            h3["chance_share"],
            h3["chance_share_ci"],
        ),
        (
            "Persistent shifts",
            h3["shifts_matched_share"],
            h3["shifts_matched_share_ci"],
            h3["shifts_chance_share"],
            h3["shifts_chance_share_ci"],
        ),
        (
            "Shifts, sign agrees",
            h3["shifts_directional_share"],
            h3["shifts_directional_share_ci"],
            h3["shifts_directional_chance"],
            h3["shifts_directional_chance_ci"],
        ),
    ]
    out = []
    for i, (label, obs, ci, ch, cci) in enumerate(rows):
        y = len(rows) - 1 - i
        ax.errorbar(
            100 * obs,
            y + 0.13,
            xerr=[[100 * (obs - ci[0])], [100 * (ci[1] - obs)]],
            fmt="o",
            ms=3.2,
            color=LARGE,
            elinewidth=0.9,
            label="break dates" if i == 0 else None,
        )
        ax.errorbar(
            100 * ch,
            y - 0.13,
            xerr=[[100 * (ch - cci[0])], [100 * (cci[1] - ch)]],
            fmt="o",
            ms=3.2,
            color=NAIVE,
            elinewidth=0.9,
            label="random dates" if i == 0 else None,
        )
        out.append(
            dict(
                row=label,
                observed=obs,
                lo=ci[0],
                hi=ci[1],
                chance=ch,
                chance_lo=cci[0],
                chance_hi=cci[1],
            )
        )
    ax.set_yticks(range(len(rows)))
    ax.set_yticklabels([r[0] for r in rows][::-1])
    ax.set_ylim(-0.6, len(rows) - 0.4)
    ax.set_xlim(0, 65)
    ax.set_xlabel("Breaks near a dated estate event (%)")
    ax.grid(axis="x")
    ax.legend(loc="upper left", ncol=1, frameon=False, fontsize=5.8)
    fx.heading(fig, 0.005, "a   Breaks and known causes")
    pd.DataFrame(out).to_csv(DATA / "drivers_estate_breaks_a_data.csv", index=False)

    # b: share of the step not yet in the forecast, by days since the break
    ax = fig.add_axes([0.6, 0.24, 0.38, 0.62])
    t = d["h4"]
    mid = lambda g: (g.from_day + g.to_day) / 2  # noqa: E731
    g = t[(t.set == "daily record") & (t.model == "chronos2_ifs")].sort_values("from_day")
    ax.plot(mid(g), 100 * g.unabsorbed, color=DAILY, lw=1.3, label="Chronos-2, daily record")
    ax.fill_between(
        mid(g), 100 * g.unabsorbed_lo, 100 * g.unabsorbed_hi, color=DAILY, alpha=0.18, lw=0
    )
    n = t[(t.set == "daily record") & (t.model == "seasonal_naive")].sort_values("from_day")
    ax.plot(mid(n), 100 * n.unabsorbed, color=NAIVE, lw=0.9, ls="--", label="weekly naive")
    for model, color, label, off in (
        ("Large", LARGE, "Chronos-3 Large, test year", -0.06),
        ("Tree", TREE, "tree-based, test year", 0.06),
    ):
        g2 = t[(t.set == "test year") & (t.model == model)].sort_values("from_day")
        x = mid(g2) * np.exp(off)
        ax.errorbar(
            x,
            100 * g2.unabsorbed,
            yerr=[
                100 * (g2.unabsorbed - g2.unabsorbed_lo),
                100 * (g2.unabsorbed_hi - g2.unabsorbed),
            ],
            fmt="o",
            ms=3.0,
            color=color,
            elinewidth=0.9,
            label=label,
        )
    ax.axhline(0, color=style.ASH, lw=0.6, ls="--")
    ax.set_xscale("function", functions=(np.sqrt, np.square))
    ax.set_xticks([0, 1, 2, 4, 7, 14, 28, 56])
    ax.set_xticklabels(["0", "1", "2", "4", "7", "14", "28", "56"])
    ax.set_xlim(0, 50)
    ax.set_xlabel("Days since the break")
    ax.set_ylabel("Step not yet in the\none-day forecast (%)")
    ax.grid(axis="y")
    ax.set_ylim(-15, 130)
    ax.legend(loc="upper right", bbox_to_anchor=(1.0, 0.86), ncol=1, frameon=False, fontsize=5.8)
    fx.heading(fig, 0.5, "b   Forecasts after a level shift of 5% or more")
    t.to_csv(DATA / "drivers_estate_breaks_b_data.csv", index=False)
    fx.save(fig, "drivers_estate_breaks", "Breaks, causes and forecast recovery")


# ------------------------------------------------------------------------------------------
# Slide values
# ------------------------------------------------------------------------------------------


def values(d):
    proj = d["proj"]
    value("PsdsProjects", f"{len(proj)}")
    value("PsdsPhases", f"{proj.phase.nunique()}")
    s1 = d["h1s"]
    value("PsdsPanelProjects", f"{s1['psds_projects_at_panel_trusts']}")
    value("PsdsPanelTrusts", f"{s1['psds_trusts']}")
    value("PsdsHeatPumpProjects", f"{s1['psds_heat_pump_projects_at_panel_trusts']}")
    value("ControlTrusts", f"{len(s1['control_trusts'])}")
    e = d["h1"].set_index("group")
    for key, tag in (
        ("PSDS trust level", "HpTrust"),
        ("PSDS named sites", "HpNamed"),
        ("PSDS unnamed sites (placebo)", "HpPlacebo"),
        ("PSDS named sites, last winter before dropped", "HpNamedDrop"),
        ("PSDS trust level, no CHP", "HpTrustNoChp"),
        ("ERIC heat pumps added", "HpEric"),
        ("ERIC heat pumps added, no CHP", "HpEricNoChp"),
    ):
        r = e.loc[key]
        value(tag, tex_signed(r.winter_import_pct))
        value(tag + "Lo", tex_signed(r.winter_import_lo))
        value(tag + "Hi", tex_signed(r.winter_import_hi))
        value(tag + "Sites", f"{int(r.treated_sites)}")
        value(tag + "Trusts", f"{int(r.treated_trusts)}")
        value(tag + "Slope", tex_signed(r.cold_slope_pts, 2))
        value(tag + "SlopeLo", tex_signed(r.cold_slope_lo, 2))
        value(tag + "SlopeHi", tex_signed(r.cold_slope_hi, 2))
        value(tag + "Controls", f"{int(r.control_sites)}")
        pv = r.placebo_p_nac
        value(tag + "PlaceboP", f"{pv:.3f}" if pv < 0.01 else f"{pv:.2f}")
        value(tag + "PlaceboTop", tex_signed(r.placebo_nac_p95_pct))
    s2 = d["h2s"]
    value("LedSites", f"{int(d['h2']['sites'].iloc[0])}")
    value("LedUpSites", f"{s2['sites_led_up_10pts_fy2425']}")
    value("LedUpSitesLate", f"{s2['sites_led_up_10pts_fy2526']}")
    value("LedUpMedian", f"{s2['median_d1_pts_among_up']:.0f}")
    h2 = d["h2"].set_index(["band", "term"])
    for band in ("night", "evening", "day"):
        for term, tt in (("step1", "Step"), ("drift", "Drift"), ("step2", "StepLate")):
            r = h2.loc[(band, term)]
            tag = band.capitalize() + tt
            value(tag, tex_signed(r["Estimate_pct"], 2))
            value(tag + "Lo", tex_signed(r["2.5%_pct"], 2))
            value(tag + "Hi", tex_signed(r["97.5%_pct"], 2))
            value(tag + "Perm", f"{r['p_perm']:.2f}")
    h3 = d["h3"]
    br = d["br"]
    value("Sites", f"{h3['sites']}")
    value("Breaks", f"{h3['breaks']:,}")
    value("BreakSites", f"{h3['sites_with_break']}")
    value("BreaksPerSite", f"{h3['breaks'] / h3['sites']:.1f}")
    value("Shifts", f"{h3['kinds']['shift']}")
    value("Excursions", f"{h3['kinds']['excursion']}")
    value("ShiftMedian", f"{h3['shift_median_abs_change_pct']:.0f}")
    sh = br[br.kind.eq("shift")]
    value("ShiftsUp", f"{int((sh.change_pct > 0).sum())}")
    value("ShiftsDown", f"{int((sh.change_pct < 0).sum())}")
    value("ShiftsBig", f"{int((sh.abs_change_pct >= 20).sum())}")
    value("ShiftsSmall", f"{int((sh.abs_change_pct < 10).sum())}")
    value("ExcursionChp", f"{100 * h3['excursions_at_chp_sites_share']:.0f}")
    value("Beta", f"{h3['beta']:.1f}")
    value("Rho", f"{h3['rho_median']:.2f}")
    value("FalseBreak", f"{100 * h3['false_break_share_at_beta']:.0f}")
    value("PowerFive", f"{100 * h3['power']['5.0']:.0f}")
    value("BreaksHalf", f"{h3['breaks_sensitivity']['beta_x0.5']:,}")
    value("BreaksDouble", f"{h3['breaks_sensitivity']['beta_x2.0']}")
    for key, tag in (
        ("matched_share", "Matched"),
        ("shifts_matched_share", "ShiftMatched"),
        ("shifts_directional_share", "SignMatched"),
    ):
        value(tag, tex(100 * h3[key], 0))
        value(tag + "Lo", tex(100 * h3[key + "_ci"][0], 0))
        value(tag + "Hi", tex(100 * h3[key + "_ci"][1], 0))
    for key, tag in (
        ("chance_share", "Chance"),
        ("shifts_chance_share", "ShiftChance"),
        ("shifts_directional_chance", "SignChance"),
    ):
        value(tag, tex(100 * h3[key], 0))
        value(tag + "Lo", tex(100 * h3[key + "_ci"][0], 0))
        value(tag + "Hi", tex(100 * h3[key + "_ci"][1], 0))
    value("StrictBreaks", f"{h3['strict_breaks']}")
    value("StrictShifts", f"{h3['strict_shifts']}")
    value("StrictMatched", tex(100 * h3["strict_shifts_matched_share"], 0))
    value("StrictChance", tex(100 * h3["strict_shifts_chance_share"], 0))
    value("StrictP", f"{h3['strict_shifts_p']:.2f}")
    value("ShiftP", f"{h3['shifts_p_placebo']:.2f}")
    value("SignP", f"{h3['shifts_directional_p']:.2f}")
    value("MatchedP", f"{h3['p_placebo']:.2f}")
    h4, s4 = d["h4"], d["h4s"]
    value("TestBreaks", f"{s4['test_year_breaks']}")
    value("TestTrusts", f"{s4['test_year_trusts']}")
    value("DailyBreaks", f"{s4['daily_breaks']}")
    value("DailyTrusts", f"{s4['daily_trusts']}")
    value("StepMedian", f"{s4['test_year_step_median_pct']:.0f}")

    def put(tag, s, model, a):
        r = h4[(h4.set == s) & (h4.model == model) & (h4.from_day == a)].iloc[0]
        value(tag, tex(100 * r.unabsorbed, 0))
        value(tag + "Lo", tex(100 * r.unabsorbed_lo, 0))
        value(tag + "Hi", tex(100 * r.unabsorbed_hi, 0))
        value(tag + "Ratio", tex(r.abs_ratio, 2))
        value(tag + "RatioLo", tex(r.abs_ratio_lo, 2))
        value(tag + "RatioHi", tex(r.abs_ratio_hi, 2))

    put("LargeWeekOne", "test year", "Large", 0)
    put("LargeWeekTwo", "test year", "Large", 8)
    put("LargeWeekThree", "test year", "Large", 15)
    put("TreeWeekOne", "test year", "Tree", 0)
    put("TreeWeekTwo", "test year", "Tree", 8)
    put("WtreeWeekOne", "test year", "Wtree", 0)
    put("ShiftLargeWeekOne", "test year, persistent shifts", "Large", 0)
    put("ShiftTreeWeekOne", "test year, persistent shifts", "Tree", 0)
    put("DailyDayOne", "daily record", "chronos2_ifs", 1)
    put("DailyDayTwo", "daily record", "chronos2_ifs", 2)
    put("DailyWeekOne", "daily record", "chronos2_ifs", 5)
    put("DailyWeekTwo", "daily record", "chronos2_ifs", 8)
    put("NaiveWeekOne", "daily record", "seasonal_naive", 5)
    put("NaiveWeekTwo", "daily record", "seasonal_naive", 8)
    lb = pd.read_csv(RES / "h4_leads_bins.csv")
    for lead, word in ((1, "One"), (2, "Two"), (3, "Three"), (7, "Seven"), (14, "Fourteen")):
        for a, wk in ((0, "WeekOne"), (8, "WeekTwo"), (15, "WeekThree")):
            r = lb[(lb.model == f"Large_d{lead:02d}") & (lb.from_day == a)].iloc[0]
            value(f"Lead{word}{wk}", tex(100 * r.unabsorbed, 0))
            value(f"Lead{word}{wk}Lo", tex(100 * r.unabsorbed_lo, 0))
            value(f"Lead{word}{wk}Hi", tex(100 * r.unabsorbed_hi, 0))
    es = s4["error_share_14d"]["chronos2_ifs"]
    value("PostDaysShare", tex(es["share_site_days_pct"], 1))
    value("PostErrorShare", tex(es["share_abs_error_pct"], 1))
    value("ExcessShare", tex(es["excess_share_pct"], 1))
    et = s4["error_share_14d_test"]
    value("ExcessLarge", tex(et["Large"]["excess_share_pct"], 1))
    value("ExcessTree", tex(et["Tree"]["excess_share_pct"], 1))


def write_values():
    lines = ["% Written by figures_drivers_estate.py; do not edit."]
    lines += [f"\\newcommand{{\\{k}}}{{{v}}}" for k, v in sorted(VALUES.items())]
    (HERE / "drivers_estate_values.tex").write_text("\n".join(lines) + "\n")
    print("wrote drivers_estate_values.tex with", len(VALUES), "values")


if __name__ == "__main__":
    DATA.mkdir(parents=True, exist_ok=True)
    d = load()
    explain(d)
    retrofits(d)
    breaks(d)
    values(d)
    write_values()
