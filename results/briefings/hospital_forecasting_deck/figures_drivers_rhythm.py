"""Rhythm of operation and daylight: five hypotheses stated before their tests (drivers thread,
2026-12-09). The computations live in code/scripts/drivers/rhythm/ (h1_lighting.py ... h5_night_
floor.py, profiles.py) and write results/experiments/drivers/rhythm/; this script only reads
those frozen files.

H1  Lighting follows darkness: at a fixed local clock time in the late afternoon or evening,
    import is higher when that time falls after sunset. Event study in minutes from sunset
    (15:00-21:00 local, against 11:00-14:00 of the same day); second check: clock changes, real
    minus placebo five weeks earlier. Sites without CHP or solar panels.
H2  Plant timing: the morning ramp onset is earlier after colder nights (ERA5 overnight
    minimum). Minutes for each degree; site spread; clock-change shift.
H3  Christmas: weekdays from 24 Dec to 1 Jan cut daytime import about as much as weekends.
H4  School holidays: lower daytime import in the common October and February half-term weeks
    and the summer core (28 Jul-29 Aug), against nearby term weekdays.
H5  Night floor: the 02:00-04:00 mean as a share of the weekday 10:00-16:00 mean differs by site
    type, floor area, CHP and cooled or ventilated floor; change points over the record.

Time stamps: the stored meter stamps are the local wall clock (code/scripts/drivers/rhythm/
common.py; timestamp_check.csv). Uncertainty: Driscoll-Kraay 95% intervals (dates, 14-day lag)
for regressions; 3,999 draws of whole trusts for site summaries.

Writes figures/drivers_rhythm_explain.pdf, drivers_rhythm_light.pdf, drivers_rhythm_calendar.pdf,
drivers_rhythm_checks.pdf (backup: H2 and the forecast checks) and drivers_rhythm_values.tex
(macros \\Dr...).
"""

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import figures_explain_benchmark as fx  # noqa: E402

style = fx.style
ROOT = HERE.parents[2]
RES = ROOT / "results/experiments/drivers/rhythm"
VALUES = {}
MINUS = "−"
DAY_COLOR = style.BLUE
NIGHT_COLOR = style.ASH
WINTER, SUMMER = style.BLUE, style.ORANGE
AUTUMN, SPRING = style.BLUE, style.ORANGE
USE_ORDER = (
    "acute inpatient",
    "community inpatient",
    "mental health",
    "non-inpatient",
    "other or unknown",
)
USE_LABELS = (
    "Acute\ninpatient",
    "Community\ninpatient",
    "Mental\nhealth",
    "Non-\ninpatient",
    "Other or\nunknown",
)


def value(name, text):
    assert name.isalpha(), name
    VALUES["Dr" + name] = text


def tex_signed(x, digits=1):
    x = round(float(x), digits) + 0.0
    return f"{x:+.{digits}f}".replace("-", "$-$")


def tex_num(x, digits=1):
    x = round(float(x), digits) + 0.0
    return f"{x:.{digits}f}".replace("-", "$-$")


def signed(x, digits=1):
    return f"{x:+.{digits}f}".replace("-", MINUS)


def load():
    r = {}
    r["h1"] = json.loads((RES / "h1_summary.json").read_text())
    r["h1_curve"] = pd.read_csv(RES / "h1_event_study.csv")
    r["h1_clock"] = pd.read_csv(RES / "h1_clock_effects.csv")
    r["h1_slots"] = pd.read_csv(RES / "h1_clock_slots.csv")
    r["h1_sites"] = pd.read_csv(RES / "h1_site_steps.csv")
    r["h2"] = json.loads((RES / "h2_summary.json").read_text())
    r["h2_pooled"] = pd.read_csv(RES / "h2_pooled.csv")
    r["h3"] = pd.read_csv(RES / "h3_effects.csv")
    r["h3_contrasts"] = pd.read_csv(RES / "h3_contrasts.csv")
    r["h3_share"] = pd.read_csv(RES / "h3_excess_share.csv")
    r["h3_other"] = pd.read_csv(RES / "h3_other_holidays.csv")
    r["h3_fc"] = pd.read_csv(RES / "h3_forecast.csv")
    r["h4"] = pd.read_csv(RES / "h4_effects.csv")
    r["h4_fc"] = pd.read_csv(RES / "h4_forecast.csv")
    r["h5"] = json.loads((RES / "h5_summary.json").read_text())
    r["h5_sites"] = pd.read_csv(RES / "h5_sites.csv")
    r["h5_groups"] = pd.read_csv(RES / "h5_groups.csv")
    r["h5_diff"] = pd.read_csv(RES / "h5_differences.csv")
    r["h5_slopes"] = pd.read_csv(RES / "h5_slopes.csv")
    r["profiles"] = pd.read_csv(RES / "profiles.csv")
    r["sun"] = json.loads((RES / "profiles.json").read_text())
    r["stamps"] = pd.read_csv(RES / "timestamp_check.csv")
    r["h1_fc"] = pd.read_csv(RES / "h1_forecast.csv")
    return r


def clock(minutes):
    return minutes / 60


# ------------------------------------------------------------------------------------------
# Explainer
# ------------------------------------------------------------------------------------------


def explain(r):
    fig = fx.new_figure()
    ax = fig.add_axes([0.06, 0.24, 0.34, 0.62])
    prof = r["profiles"]
    hours = np.arange(48) / 2 + 0.25
    ax.axvspan(2, 4, color=style.STONE, alpha=0.6, lw=0)
    ax.axvspan(10, 16, color=style.SHELL, alpha=1.0, lw=0)
    for period, colour, label in (
        ("winter", WINTER, "December and January"),
        ("summer", SUMMER, "June and July"),
    ):
        p = prof[prof.period.eq(period)].sort_values("slot")
        ax.plot(hours, p["median"], color=colour, lw=1.2, label=label)
        sunset = clock(r["sun"]["sun"][period]["sunset"])
        ax.axvline(sunset, color=colour, lw=0.7, ls=(0, (2, 2)))
    fx.hour_axis(ax)
    ax.set_ylim(0, None)
    ax.set_ylabel("Weekday import (% of site mean)", labelpad=1.5)
    ax.set_xlabel("Local time (h)", labelpad=1.5)
    ax.text(3, 4, "Night\nfloor", ha="center", va="bottom", fontsize=5.6, color=style.ASH)
    ax.text(13, 4, "Weekday\ndaytime", ha="center", va="bottom", fontsize=5.6, color=style.ASH)
    ax.legend(
        [Line2D([], [], color=c, lw=1.2) for c in (WINTER, SUMMER)]
        + [Line2D([], [], color=style.ASH, lw=0.7, ls=(0, (2, 2)))],
        ["December and January", "June and July", "Sunset"],
        loc="upper center",
        bbox_to_anchor=(0.5, -0.24),
        ncol=3,
        fontsize=5.8,
        frameon=False,
        handlelength=1.4,
        columnspacing=0.9,
    )
    fx.heading(fig, 0.005, f"a   Median weekday profile, {r['sun']['sites']} sites")

    blocks = [
        (
            "H1  Lighting follows darkness",
            "Same clock time, after sunset: higher import. Test: minutes from\nsunset, 15:00 to 21:00; check: the seven clock changes.",
        ),
        (
            "H2  Plant starts earlier after cold nights",
            "Ramp onset (30% of the rise from night to day) against the\novernight minimum temperature; check: the next night (placebo).",
        ),
        (
            "H3  Christmas weekdays act like holidays",
            "Daytime cut on weekdays from 24 December to 1 January against\nthe weekend cut, four winters; check: night import.",
        ),
        (
            "H4  School holidays lower daytime import",
            "Half-term weeks and the summer core against nearby term\nweekdays; checks: night import, a placebo week.",
        ),
        (
            "H5  Night floor depends on site type",
            "02:00 to 04:00 mean in % of the weekday 10:00 to 16:00 mean,\nacross sites; change points in the weekly night import.",
        ),
    ]
    y = 0.965
    for head, text in blocks:
        fig.text(0.47, y, head, weight="bold", fontsize=6.4, va="top")
        fig.text(0.47, y - 0.072, text, fontsize=5.8, va="top", linespacing=1.3)
        y -= 0.195
    fx.save(fig, "drivers_rhythm_explain", "Rhythm of operation and daylight: five hypotheses")


# ------------------------------------------------------------------------------------------
# H1: darkness and clock changes
# ------------------------------------------------------------------------------------------


def light(r):
    fig = fx.new_figure()
    ax = fig.add_axes([0.075, 0.27, 0.38, 0.59])
    cur = r["h1_curve"]
    cur = cur[cur["sample"].eq("all days")].sort_values("bin")
    x = cur.bin + 10
    ax.axhline(0, color=style.ASH, lw=0.6)
    ax.axvline(0, color=style.ASH, lw=0.6, ls=(0, (2, 2)))
    ax.fill_between(x, cur.lo, cur.hi, color=DAY_COLOR, alpha=0.18, lw=0)
    ax.plot(x, cur.estimate, color=DAY_COLOR, lw=1.2)
    for lo, hi in ((-120, -60), (60, 120)):
        ax.axvspan(lo, hi, color=style.STONE, alpha=0.45, lw=0)
    ax.set_xlim(-240, 240)
    ax.set_xticks([-240, -120, 0, 120, 240])
    ax.set_xticklabels(
        [f"{v:+d}".replace("-", MINUS) if v else "0" for v in (-240, -120, 0, 120, 240)]
    )
    ax.set_xlabel("Minutes from sunset at the same clock time", labelpad=1.5)
    ax.set_ylabel("Import against 11:00–14:00 (points)", labelpad=1.5)
    ax.grid(axis="y")
    step = next(s for s in r["h1"]["steps"] if s["sample"] == "all days")
    ax.text(
        0.0,
        1.03,
        f"Step (grey bands): {signed(step['estimate'])} points "
        f"({signed(step['lo'])} to {signed(step['hi'])})",
        transform=ax.transAxes,
        fontsize=5.8,
        color=style.ASH,
        va="bottom",
    )
    fx.heading(fig, 0.005, "a   Seasonal drift of sunset, 15:00 to 21:00")

    bx = fig.add_axes([0.60, 0.27, 0.365, 0.59])
    sl = r["h1_slots"]
    sl = sl[sl.group.eq("no solar")]
    bx.axhline(0, color=style.ASH, lw=0.6)
    for kind, colour, label in (
        ("autumn", AUTUMN, "autumn: evenings darker"),
        ("spring", SPRING, "spring: evenings lighter"),
    ):
        g = sl[sl.kind.eq(kind)].sort_values("slot")
        h = g.slot / 2 + 0.25
        bx.fill_between(h, g.lo, g.hi, color=colour, alpha=0.18, lw=0)
        bx.plot(h, g["diff"], color=colour, lw=1.1, label=label)
        band = g[g.band.abs() >= 0.5]
        eve = band[band.slot >= 24]
        if len(eve):
            bx.axvspan(eve.slot.min() / 2, eve.slot.max() / 2 + 0.5, color=colour, alpha=0.10, lw=0)
    fx.hour_axis(bx)
    bx.set_xlim(4, 22)
    bx.set_xticks([4, 8, 12, 16, 20])
    bx.set_xticklabels(["04", "08", "12", "16", "20"])
    bx.set_xlabel("Local time (h)", labelpad=1.5)
    bx.set_ylabel("Real minus placebo change (points)", labelpad=1.5)
    eff = r["h1_clock"]
    e = eff[eff.group.eq("no solar") & eff.part.eq("evening") & eff.value.eq("effect")].iloc[0]
    bx.text(
        0.0,
        1.03,
        f"Evening band, one hour darker: {signed(e['mean'])} points "
        f"({signed(e['lo'])} to {signed(e['hi'])})",
        transform=bx.transAxes,
        fontsize=5.8,
        color=style.ASH,
        va="bottom",
    )
    bx.legend(
        loc="upper center",
        bbox_to_anchor=(0.5, -0.24),
        ncol=2,
        fontsize=5.8,
        frameon=False,
        handlelength=1.4,
        columnspacing=0.9,
    )
    fx.heading(fig, 0.51, "b   Clock changes: after minus before, weekdays")
    fx.save(fig, "drivers_rhythm_light", "Darkness and evening import")


# ------------------------------------------------------------------------------------------
# H3, H4 and H5: calendar and night floor
# ------------------------------------------------------------------------------------------


def calendar_rows(r):
    e = r["h3"]
    e = e[e["sample"].eq("all winters")]
    rows = []
    for term, label in (
        ("weekend", "Ordinary weekend"),
        ("xmas_bh", "Christmas bank holiday"),
        ("xmas_weekday", "Christmas weekday"),
        ("jan_return", "First weekdays of January"),
    ):
        day = e[(e.term == term) & e.outcome.eq("log_day_kw")].iloc[0]
        night = e[(e.term == term) & e.outcome.eq("log_night_kw")].iloc[0]
        rows.append((label, day.pct, day.pct_lo, day.pct_hi, night.pct, night.pct_lo, night.pct_hi))
    h4 = r["h4"]
    for window, label in (
        ("October half-term", "October half-term"),
        ("February half-term", "February half-term"),
        ("summer core", "Summer holiday core"),
    ):
        day = h4[h4.window.eq(window) & h4.role.eq("primary")].iloc[0]
        night = h4[h4.window.eq(window) & h4.role.eq("placebo: night")].iloc[0]
        rows.append((label, day.pct, day.pct_lo, day.pct_hi, night.pct, night.pct_lo, night.pct_hi))
    return rows


def calendar(r):
    fig = fx.new_figure()
    ax = fig.add_axes([0.205, 0.27, 0.27, 0.59])
    rows = calendar_rows(r)
    n = len(rows)
    for i, (_, d, dlo, dhi, nt, nlo, nhi) in enumerate(rows):
        yv = n - 1 - i
        ax.plot([dlo, dhi], [yv + 0.13] * 2, color=DAY_COLOR, lw=0.9)
        ax.plot(d, yv + 0.13, "o", ms=3.0, color=DAY_COLOR)
        ax.plot([nlo, nhi], [yv - 0.13] * 2, color=NIGHT_COLOR, lw=0.9)
        ax.plot(nt, yv - 0.13, "o", ms=3.0, mfc="white", mec=NIGHT_COLOR, mew=0.7)
    ax.axhline(2.5, color=style.STONE, lw=0.5)
    ax.set_yticks(range(n)[::-1], [row[0] for row in rows], fontsize=5.9)
    ax.set_ylim(-0.6, n - 0.4)
    ax.tick_params(axis="y", length=0)
    ax.axvline(0, color=style.ASH, lw=0.6)
    ax.set_xlim(-45, 5)
    ax.set_xlabel("Change against ordinary weekdays (%)", labelpad=1.5)
    ax.grid(axis="x")
    ax.spines["left"].set_visible(False)
    ax.legend(
        [
            Line2D([], [], color=DAY_COLOR, marker="o", ms=3.0, lw=0.9),
            Line2D([], [], color=NIGHT_COLOR, marker="o", ms=3.0, mfc="white", lw=0.9),
        ],
        ["daytime", "night (00:00–05:00)"],
        loc="upper center",
        bbox_to_anchor=(0.3, -0.24),
        ncol=2,
        fontsize=5.8,
        frameon=False,
        handlelength=1.4,
        columnspacing=0.9,
    )
    fx.heading(fig, 0.005, "a   Christmas and school holidays, sites without CHP")

    bx = fig.add_axes([0.585, 0.27, 0.40, 0.59])
    s = r["h5_sites"].dropna(subset=["ratio_pct"])
    rng = np.random.default_rng(7)
    for k, use in enumerate(USE_ORDER):
        g = s[s["use"].eq(use)]
        for chp, colour in ((False, style.BLUE), (True, style.ORANGE)):
            gg = g[g.is_chp.eq(chp)]
            xs = k + rng.uniform(-0.22, 0.22, len(gg))
            bx.scatter(xs, gg.ratio_pct, s=7, color=colour, alpha=0.75, lw=0)
        grp = r["h5_groups"]
        row = grp[grp["use"].eq(use) & grp.chp.eq("all")]
        if len(row):
            row = row.iloc[0]
            bx.plot([k + 0.3] * 2, [row.lo, row.hi], color=style.CHARCOAL, lw=0.9)
            bx.plot(k + 0.3, row["mean"], marker="_", ms=6, mew=1.2, color=style.CHARCOAL)
    bx.set_xticks(range(len(USE_ORDER)), USE_LABELS, fontsize=5.7)
    bx.tick_params(axis="x", length=0)
    bx.set_xlim(-0.5, len(USE_ORDER) - 0.4)
    bx.set_ylim(0, min(160, float(np.nanmax(s.ratio_pct)) + 5))
    bx.set_ylabel("Night floor (% of weekday daytime)", labelpad=1.5)
    bx.axhline(100, color=style.ASH, lw=0.6, ls=(0, (2, 2)))
    bx.grid(axis="y")
    bx.legend(
        [
            Line2D([], [], color=style.BLUE, marker="o", ms=2.8, lw=0),
            Line2D([], [], color=style.ORANGE, marker="o", ms=2.8, lw=0),
            Line2D([], [], color=style.CHARCOAL, marker="_", ms=6, mew=1.2, lw=0.9),
        ],
        ["no CHP", "on-site CHP", "mean, 95% interval"],
        loc="upper center",
        bbox_to_anchor=(0.5, -0.24),
        ncol=3,
        fontsize=5.8,
        frameon=False,
        handlelength=1.2,
        columnspacing=0.9,
    )
    fx.heading(fig, 0.51, f"b   Night floor by site type, {len(s)} sites")
    fx.save(fig, "drivers_rhythm_calendar", "Calendar effects and the night floor")


# ------------------------------------------------------------------------------------------
# Backup: H2 and the forecast checks
# ------------------------------------------------------------------------------------------


def checks(r):
    fig = fx.new_figure()
    ax = fig.add_axes([0.20, 0.27, 0.27, 0.59])
    p = r["h2_pooled"]
    rows = []
    for group, daytype, label in (
        ("no CHP", "weekday", "No CHP, weekdays"),
        ("no CHP", "weekend", "No CHP, weekends"),
        ("CHP", "weekday", "CHP, weekdays"),
        ("CHP", "weekend", "CHP, weekends"),
    ):
        g = p[p.group.eq(group) & p.daytype.eq(daytype) & p.measure.eq("onset")]
        prim = g[g.role.eq("primary")].iloc[0]
        plc = g[g.role.eq("placebo: next night") & g.term.eq("tmin_next")].iloc[0]
        rows.append((label, prim, plc))
    n = len(rows)
    for i, (_, prim, plc) in enumerate(rows):
        yv = n - 1 - i
        ax.plot([prim.lo, prim.hi], [yv + 0.13] * 2, color=DAY_COLOR, lw=0.9)
        ax.plot(prim.estimate, yv + 0.13, "o", ms=3.0, color=DAY_COLOR)
        ax.plot([plc.lo, plc.hi], [yv - 0.13] * 2, color=NIGHT_COLOR, lw=0.9)
        ax.plot(plc.estimate, yv - 0.13, "o", ms=3.0, mfc="white", mec=NIGHT_COLOR, mew=0.7)
    ax.set_yticks(range(n)[::-1], [row[0] for row in rows], fontsize=5.9)
    ax.set_ylim(-0.6, n - 0.4)
    ax.tick_params(axis="y", length=0)
    ax.axvline(0, color=style.ASH, lw=0.6)
    ax.set_xlabel("Onset later for each °C warmer night (min)", labelpad=1.5)
    ax.grid(axis="x")
    ax.spines["left"].set_visible(False)
    ax.legend(
        [
            Line2D([], [], color=DAY_COLOR, marker="o", ms=3.0, lw=0.9),
            Line2D([], [], color=NIGHT_COLOR, marker="o", ms=3.0, mfc="white", lw=0.9),
        ],
        ["the night before", "the night after (placebo)"],
        loc="upper center",
        bbox_to_anchor=(0.3, -0.24),
        ncol=2,
        fontsize=5.8,
        frameon=False,
        handlelength=1.4,
        columnspacing=0.9,
    )
    fx.heading(fig, 0.005, "a   Morning start-up against the overnight minimum")

    bx = fig.add_axes([0.70, 0.27, 0.28, 0.59])
    fc3 = r["h3_fc"].set_index("cls")
    fc4 = r["h4_fc"].set_index("cls")
    items = [
        ("Winter weekdays", fc3.loc["winter weekday"]),
        ("Winter weekends", fc3.loc["winter weekend"]),
        ("23 December", fc3.loc["23 December"]),
        ("28 December (Sunday)", fc3.loc["Christmas window"]),
        ("2 January", fc3.loc["2 January"]),
        ("Term weekdays", fc4.loc["nearby term weekday"]),
        ("Half-term weekdays", fc4.loc["half-term weekday"]),
        ("Summer-core weekdays", fc4.loc["summer-core weekday"]),
    ]
    n = len(items)
    for i, (_, row) in enumerate(items):
        yv = n - 1 - i
        bx.plot([row.bias_lo, row.bias_hi], [yv, yv], color=style.BLUE, lw=0.9)
        bx.plot(row.bias, yv, "o", ms=3.0, color=style.BLUE)
    bx.set_yticks(range(n)[::-1], [it[0] for it in items], fontsize=5.9)
    bx.set_ylim(-0.6, n - 0.4)
    bx.tick_params(axis="y", length=0)
    bx.axvline(0, color=style.ASH, lw=0.6)
    bx.set_xlabel("Reading minus forecast (% of the day)", labelpad=1.5)
    bx.grid(axis="x")
    bx.spines["left"].set_visible(False)
    fx.heading(fig, 0.51, "b   Chronos-3 Large, one day ahead, scored test days")
    fx.save(fig, "drivers_rhythm_checks", "Start-up timing and forecast checks")


# ------------------------------------------------------------------------------------------
# Values
# ------------------------------------------------------------------------------------------


def values(r):
    h1 = r["h1"]
    step = {s["sample"]: s for s in h1["steps"]}

    def put(tag, est, lo, hi, digits=1):
        value(tag, tex_signed(est, digits))
        value(tag + "Lo", tex_signed(lo, digits))
        value(tag + "Hi", tex_signed(hi, digits))

    put("Step", step["all days"]["estimate"], step["all days"]["lo"], step["all days"]["hi"])
    put("StepWeekday", step["weekdays"]["estimate"], step["weekdays"]["lo"], step["weekdays"]["hi"])
    put("StepWeekend", step["weekends"]["estimate"], step["weekends"]["lo"], step["weekends"]["hi"])
    put(
        "StepFirst",
        step["first half"]["estimate"],
        step["first half"]["lo"],
        step["first half"]["hi"],
    )
    put(
        "StepSecond",
        step["second half"]["estimate"],
        step["second half"]["lo"],
        step["second half"]["hi"],
    )
    sol = step["solar sites, all days"]
    put("StepSolar", sol["estimate"], sol["lo"], sol["hi"])
    value("LightSites", str(h1["sites"]))
    value("SolarSites", str(h1["solar_sites"]))
    eff = r["h1_clock"]

    def clock_row(group, part, val="effect"):
        return eff[eff.group.eq(group) & eff.part.eq(part) & eff.value.eq(val)].iloc[0]

    for tag, part in (("ClockEve", "evening"), ("ClockMorn", "morning"), ("ClockBoth", "both")):
        row = clock_row("no solar", part)
        put(tag, row["mean"], row.lo, row.hi)
    for tag, part in (("ClockAutumn", "both, autumn"), ("ClockSpring", "both, spring")):
        row = clock_row("no solar", part)
        put(tag, row["mean"], row.lo, row.hi)
    row = clock_row("solar", "evening")
    put("ClockEveSolar", row["mean"], row.lo, row.hi)
    for tag, part in (("ClockEveLocal", "evening"), ("ClockMornLocal", "morning")):
        row = clock_row("no solar", part, "effect_local")
        put(tag, row["mean"], row.lo, row.hi)
    value("StepKw", tex_num(h1["site_step_kw_median"], 1))
    value("StepKwLo", tex_num(h1["site_step_kw_median_ci"][0], 1))
    value("StepKwHi", tex_num(h1["site_step_kw_median_ci"][1], 1))
    value("StepPct", tex_num(h1["site_step_pct_median"], 1))
    value("StepPctLo", tex_num(h1["site_step_pct_median_ci"][0], 1))
    value("StepPctHi", tex_num(h1["site_step_pct_median_ci"][1], 1))
    value("StepWm", tex_num(h1["w_m2_median"], 2))
    value("StepWmLo", tex_num(h1["w_m2_median_ci"][0], 2))
    value("StepWmHi", tex_num(h1["w_m2_median_ci"][1], 2))
    value("BenchWm", tex_num(h1["benchmark_w_m2"], 1))
    value("BenchShare", tex_num(100 * h1["share_of_benchmark_median"], 0))
    value("BenchShareLo", tex_num(100 * h1["share_of_benchmark_median_ci"][0], 0))
    value("BenchShareHi", tex_num(100 * h1["share_of_benchmark_median_ci"][1], 0))
    value("AreaSites", str(h1["area_sites"]))
    value("StepSitesUp", str(h1["sites_positive_significant"]))
    value("StepSitesDown", str(h1["sites_negative_significant"]))

    # H2
    h2 = r["h2"]
    p = r["h2_pooled"]

    def onset(group, daytype, role="primary", term="tmin", measure="onset"):
        g = p[
            p.group.eq(group)
            & p.daytype.eq(daytype)
            & p.role.eq(role)
            & p.term.eq(term)
            & p.measure.eq(measure)
        ]
        return g.iloc[0]

    for tag, args in (
        ("Onset", ("no CHP", "weekday")),
        ("OnsetWeekend", ("no CHP", "weekend")),
        ("OnsetChp", ("CHP", "weekday")),
        ("OnsetChpWeekend", ("CHP", "weekend")),
        ("OnsetPlacebo", ("no CHP", "weekday", "placebo: next night", "tmin_next")),
        ("OnsetChpPlacebo", ("CHP", "weekday", "placebo: next night", "tmin_next")),
        ("OnsetHalf", ("no CHP", "weekday", "alternative: half-rise", "tmin", "half_rise")),
    ):
        row = onset(*args)
        put(tag, row.estimate, row.lo, row.hi, 2)
    value("OnsetSites", str(int(onset("no CHP", "weekday").sites)))
    value("OnsetChpSites", str(int(onset("CHP", "weekday").sites)))
    minutes = h2["onset_median_of_sites"]
    value("OnsetClock", f"{int(minutes // 60):02d}:{int(round(minutes % 60)):02d}")
    value("OnsetIqr", tex_num(h2["iqr_median"], 0))
    value("FixedShare", tex_num(100 * h2["fixed_share"], 0))
    value("FixedShareLo", tex_num(100 * h2["fixed_share_ci"][0], 0))
    value("FixedShareHi", tex_num(100 * h2["fixed_share_ci"][1], 0))
    value("SiteSlopeSites", str(h2["per_site_sites"]))
    value("MovesEarly", str(h2["moves_n"]))
    value("MovesLate", str(h2["later_when_cold_n"]))
    value("GmtSites", str(h2["clock_gmt_n"]))
    value("ClockSites", str(h2["clock_sites"]))
    put("ClockShift", h2["clock_shift_median"], *h2["clock_shift_median_ci"])

    # H3
    e = r["h3"]
    w = e[e["sample"].eq("all winters")]

    def h3(term, outcome="log_day_kw"):
        return w[(w.term == term) & (w.outcome == outcome)].iloc[0]

    for tag, term in (
        ("Weekend", "weekend"),
        ("XmasBh", "xmas_bh"),
        ("XmasWeekday", "xmas_weekday"),
        ("XmasWeekend", "xmas_weekend"),
        ("JanReturn", "jan_return"),
    ):
        row = h3(term)
        put(tag, row.pct, row.pct_lo, row.pct_hi)
        value(tag + "Cut", tex_num(-row.pct, 1))  # size of the cut, no sign
        row = h3(term, "log_night_kw")
        put(tag + "Night", row.pct, row.pct_lo, row.pct_hi)
    con = r["h3_contrasts"]
    main = con[con["sample"].eq("all winters") & con.outcome.eq("log_day_kw")].iloc[0]
    value("XmasRatio", tex_num(main.ratio_estimate, 2))
    value("XmasRatioLo", tex_num(main.ratio_lo, 2))
    value("XmasRatioHi", tex_num(main.ratio_hi, 2))
    per = con[con["sample"].str.startswith("winter")]
    value("XmasRatioMin", tex_num(per.ratio_estimate.min(), 2))
    value("XmasRatioMax", tex_num(per.ratio_estimate.max(), 2))
    value("XmasSites", str(int(main.sites)))
    share = r["h3_share"].set_index("cls")
    value("ExcessWeekend", tex_num(share.loc["ordinary weekend", "lost_median"], 0))
    value("ExcessXmas", tex_num(share.loc["Christmas weekday", "lost_median"], 0))
    value("ExcessXmasLo", tex_num(share.loc["Christmas weekday", "lo"], 0))
    value("ExcessXmasHi", tex_num(share.loc["Christmas weekday", "hi"], 0))
    oth = r["h3_other"]
    row = oth[oth.term.eq("bh_other") & oth.outcome.eq("log_day_kw")].iloc[0]
    put("OtherBh", row.pct, row.pct_lo, row.pct_hi)
    fc = r["h3_fc"].set_index("cls")
    put(
        "JanBias",
        fc.loc["2 January", "bias"],
        fc.loc["2 January", "bias_lo"],
        fc.loc["2 January", "bias_hi"],
    )
    put(
        "DecBias",
        fc.loc["23 December", "bias"],
        fc.loc["23 December", "bias_lo"],
        fc.loc["23 December", "bias_hi"],
    )
    put(
        "XmasSunBias",
        fc.loc["Christmas window", "bias"],
        fc.loc["Christmas window", "bias_lo"],
        fc.loc["Christmas window", "bias_hi"],
    )
    put(
        "WinterBias",
        fc.loc["winter weekday", "bias"],
        fc.loc["winter weekday", "bias_lo"],
        fc.loc["winter weekday", "bias_hi"],
    )
    value("JanAbs", tex_num(fc.loc["2 January", "abs_error"], 1))
    value("WinterAbs", tex_num(fc.loc["winter weekday", "abs_error"], 1))

    # H4
    h4 = r["h4"]

    def h4row(window, role):
        return h4[h4.window.eq(window) & h4.role.eq(role)].iloc[0]

    for tag, window in (
        ("Oct", "October half-term"),
        ("Feb", "February half-term"),
        ("Summer", "summer core"),
    ):
        for suffix, role in (
            ("", "primary"),
            ("Night", "placebo: night"),
            ("Diff", "alternative: day minus night"),
        ):
            row = h4row(window, role)
            put(tag + suffix, row.pct, row.pct_lo, row.pct_hi)
        if window != "summer core":
            row = h4row(window, "placebo: four weeks earlier")
            put(tag + "Placebo", row.pct, row.pct_lo, row.pct_hi)
    fc4 = r["h4_fc"].set_index("cls")
    for tag, cls in (
        ("HalfTermBias", "half-term weekday"),
        ("SummerBias", "summer-core weekday"),
        ("TermBias", "nearby term weekday"),
    ):
        put(tag, fc4.loc[cls, "bias"], fc4.loc[cls, "bias_lo"], fc4.loc[cls, "bias_hi"])

    # H5
    h5 = r["h5"]
    grp = r["h5_groups"]

    def g5(use, chp="all"):
        return grp[grp["use"].eq(use) & grp.chp.eq(chp)].iloc[0]

    for tag, use in (
        ("Acute", "acute inpatient"),
        ("Community", "community inpatient"),
        ("Mental", "mental health"),
        ("NonIn", "non-inpatient"),
    ):
        row = g5(use)
        value("Floor" + tag, tex_num(row["mean"], 0))
        value("Floor" + tag + "Lo", tex_num(row.lo, 0))
        value("Floor" + tag + "Hi", tex_num(row.hi, 0))
        value("Floor" + tag + "N", str(int(row.sites)))
    d = r["h5_diff"].set_index("a")
    for tag, a in (
        ("GapAcute", "acute inpatient"),
        ("GapCommunity", "community inpatient"),
        ("GapMental", "mental health"),
        ("GapChp", "CHP"),
    ):
        put(tag, d.loc[a, "diff"], d.loc[a, "lo"], d.loc[a, "hi"])
    sl = r["h5_slopes"]

    def s5(factor, controls="none", sites="no CHP"):
        return sl[sl.factor.eq(factor) & sl.controls.eq(controls) & sl.sites.eq(sites)].iloc[0]

    for tag, factor, controls, scale_fn in (
        ("FloorArea", "log_floor", "inpatient_num", lambda row: 1 / row.sd),  # per tenfold
        ("FloorCooled", "cooled_vent_pct", "inpatient_num+log_floor", lambda row: 50 / row.sd),
        ("FloorInpatient", "inpatient_num", "log_floor+cooled_vent_pct", lambda row: 1 / row.sd),
    ):
        row = s5(factor, controls)
        k = scale_fn(row)
        put(tag, row.slope * k, row.lo * k, row.hi * k)
        value(tag + "N", str(int(row.n)))
    value("FloorSites", str(h5["sites"]))
    value("FloorMedian", tex_num(h5["ratio_median"], 0))
    value("CpSites", str(h5["change_sites"]))
    value("CpSteps", str(h5["steps"]))
    value("CpDown", str(h5["steps_down"]))
    value("CpUp", str(h5["steps_up"]))
    value("CpDownNight", str(h5["steps_down_night_only"]))
    value("CpDownSites", str(h5["sites_with_down_step"]))
    value("CpNull", tex_num(h5["null_steps_expected"], 0))
    value("CpNullDown", tex_num(h5["null_down_expected"], 0))
    value("DriftSites", str(h5["drift_sites"]))
    put("Drift", h5["drift_night_change_median"], *h5["drift_night_change_median_ci"])
    value("DriftDownShare", tex_num(100 * h5["drift_share_down_10"], 0))
    led = h5["led"]
    k = 10 / led["sd"]  # per 10 points more LED coverage
    put("Led", led["slope"] * k, led["lo"] * k, led["hi"] * k)
    value("LedN", str(int(led["n"])))
    fc = h5["forecast"]
    k = 10 / fc["sd"]  # per 10 points higher night floor
    put("FloorCrps", fc["slope"] * k, fc["lo"] * k, fc["hi"] * k, 2)
    value("FloorCrpsN", str(int(fc["n"])))
    fc = h5["forecast_chp_held"]
    k = 10 / fc["sd"]
    put("FloorCrpsChp", fc["slope"] * k, fc["lo"] * k, fc["hi"] * k, 2)

    f1 = r["h1_fc"].set_index("kind")
    put("ClockFc", f1.loc["both", "diff"], f1.loc["both", "lo"], f1.loc["both", "hi"])

    st = r["stamps"]
    st = st[st.stored.isin(["01:00", "01:30"])]
    value("StampMin", tex_num(100 * st.interpolated_share.min(), 0))
    value("StampMax", tex_num(100 * st.interpolated_share.max(), 0))


def write_values():
    lines = ["% Written by figures_drivers_rhythm.py; do not edit."]
    lines += [f"\\newcommand{{\\{k}}}{{{v}}}" for k, v in sorted(VALUES.items())]
    (HERE / "drivers_rhythm_values.tex").write_text("\n".join(lines) + "\n")
    print("wrote drivers_rhythm_values.tex with", len(VALUES), "values")


if __name__ == "__main__":
    results = load()
    explain(results)
    light(results)
    calendar(results)
    checks(results)
    values(results)
    write_values()
