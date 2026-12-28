"""Priors for Chronos-3 Large: a temperature correction after the forecast, and known calendar
inputs on bank holidays (drivers study, 2026-12-09).

Temperature screen (code/scripts/hospital_forecast/chronos3_pooled_correction.py): the archived
Chronos-3 Large forecasts on the 69 scheduled test dates; daily error r = log(import / forecast
median sum); the temperature anomaly is the ERA5 daily mean of the target day minus the mean of
the seven days before the issue day (an oracle: better than any weather forecast). Corrections
fitted with rolling origins (earlier dates whose readings had ended at issue).

Special days (code/scripts/hospital_forecast/chronos3_calendar_prior.py): one-day-ahead
forecasts of Chronos-3 Large with no input and with a known holiday flag, and a six-Sunday prior,
on bank holidays, the days after, the Christmas period and ordinary control days.

Writes figures/priors_temperature.pdf, figures/priors_holidays.pdf (when the special-day run is
complete) and priors_values.tex (macros \\Pc... and \\Ph...). Intervals: 95%, 999 draws of 14-day
date blocks (temperature screen) or 3,999 draws of whole days (special days).
"""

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
import _deck as style  # noqa: E402

WIDTH, HEIGHT = 145.6, 52.6
STUDY = ROOT / "results/experiments/hospital_forecast/main"
POOLED = STUDY / "chronos3_pooled"
CALENDAR = STUDY / "chronos3_calendar"
LEADS = [1, 2, 3, 7, 14]
MINUS = "−"
VALUES = {}
BINS = [-np.inf, -6, -4, -2, 0, 2, 4, 6, np.inf]
BIN_LABELS = ["≤−6", "−6 to −4", "−4 to −2", "−2 to 0", "0 to 2", "2 to 4", "4 to 6", "≥6"]
# Corrections in a fixed order: label, colour, marker.
CORRECTIONS = {
    "slope": ("temperature only", style.BLUE, "o"),
    "level": ("pooled shift", style.MID_GREY, "s"),
    "full": ("site, temperature, weekend", style.ORANGE, "D"),
}


def value(prefix, name, text):
    assert name.isalpha(), name
    VALUES[prefix + name] = text


def tex_signed(x, digits=1):
    x = round(float(x), digits) + 0.0
    return f"{x:+.{digits}f}".replace("-", "$-$")


def tex_num(x, digits=1):
    x = round(float(x), digits) + 0.0
    return f"{x:.{digits}f}".replace("-", "$-$")


def canvas():
    style.setup()
    return plt.figure(figsize=(WIDTH * style.MM, HEIGHT * style.MM))


def heading(fig, x, text):
    fig.text(x, 0.975, text, weight="bold", va="top", fontsize=6.9)


def clean(ax, keep=("left", "bottom")):
    for side in ("left", "bottom", "top", "right"):
        ax.spines[side].set_visible(side in keep)


def binned(cells, rng, draws=999):
    """Mean daily error (%) in each anomaly bin, 95% interval over 14-day date blocks."""
    c = cells.assign(err=100 * (np.exp(cells.r) - 1), bin=pd.cut(cells.anom, BINS, labels=False))
    c["block"] = (c.date - c.date.min()).dt.days // 14
    blocks = c.block.unique()
    by_block = {b: g for b, g in c.groupby("block")}
    point = c.groupby("bin").err.mean()
    boots = []
    for _ in range(draws):
        sample = pd.concat([by_block[b] for b in rng.choice(blocks, len(blocks))])
        boots.append(sample.groupby("bin").err.mean().reindex(point.index))
    boots = pd.concat(boots, axis=1)
    out = pd.DataFrame(
        dict(
            mean=point,
            lo=boots.quantile(0.025, axis=1),
            hi=boots.quantile(0.975, axis=1),
            cells=c.groupby("bin").size(),
        )
    )
    return out.reset_index()


def temperature():
    cells = pd.read_parquet(POOLED / "cells.parquet")
    paired = pd.read_csv(POOLED / "paired.csv")
    slopes = pd.read_csv(POOLED / "slopes.csv")
    rng = np.random.default_rng(413)
    lead1 = binned(cells[cells.lead == 1], rng)

    fig = canvas()
    heading(fig, 0.0, "Daily error of Chronos-3 Large, one day ahead, %")
    heading(fig, 0.54, "CRPS change against Chronos-3 Large, points")
    ax = fig.add_axes([0.075, 0.3, 0.4, 0.56])
    x = np.arange(len(lead1))
    ax.axhline(0, color=style.MID_GREY, lw=0.8, ls="--")
    # A bin whose site-days all fall in one 14-day block has no interval: open marker.
    single = (lead1.hi - lead1.lo) < 1e-9
    ok = lead1[~single]
    ax.errorbar(
        x[~single],
        ok["mean"],
        yerr=[ok["mean"] - ok.lo, ok.hi - ok["mean"]],
        fmt="o",
        ms=3.2,
        color=style.BLUE,
        elinewidth=0.9,
        capsize=0,
    )
    ax.plot(x[single], lead1["mean"][single], "o", ms=3.2, mfc="white", mec=style.BLUE, mew=0.9)
    ax.set_xticks(x, BIN_LABELS, fontsize=5.6)
    ax.set_xlabel("Temperature change against the week before issue, °C", fontsize=6.2)
    ax.set_ylim(-6, 12)
    ax.set_yticks([-6, -3, 0, 3, 6, 9, 12])
    ax.grid(axis="y")
    clean(ax)

    ax2 = fig.add_axes([0.6, 0.3, 0.38, 0.56])
    ax2.axhline(0, color=style.MID_GREY, lw=0.8, ls="--")
    offsets = np.linspace(-0.22, 0.22, len(CORRECTIONS))
    for (model, (label, color, marker)), dx in zip(CORRECTIONS.items(), offsets):  # noqa: B905
        p = paired[paired.model == model].set_index("lead").loc[LEADS]
        xs = np.arange(len(LEADS)) + dx
        ax2.errorbar(
            xs,
            p.change,
            yerr=[p.change - p.lo, p.hi - p.change],
            fmt=marker,
            ms=3.0,
            color=color,
            elinewidth=0.9,
            capsize=0,
            label=label,
        )
    ax2.set_xticks(range(len(LEADS)), [f"{h} d" for h in LEADS])
    ax2.set_xlabel("Lead", fontsize=6.2)
    ax2.set_ylim(-0.2, 0.6)
    ax2.grid(axis="y")
    clean(ax2)
    fig.legend(
        loc="upper center",
        bbox_to_anchor=(0.775, 0.12),
        ncol=3,
        frameon=False,
        fontsize=5.8,
        handlelength=1.0,
        columnspacing=0.8,
        handletextpad=0.3,
    )
    fig.savefig(
        HERE / "figures/priors_temperature.pdf",
        metadata={"Title": "Temperature correction of Chronos-3 Large", "CreationDate": None},
    )
    plt.close(fig)
    lead1.to_csv(POOLED / "figure_binned_lead1.csv", index=False)
    print("wrote figures/priors_temperature.pdf")

    # Slide numbers.
    s1 = slopes[(slopes.lead == 1)].set_index("side")
    for side, tag in (("all", "All"), ("colder", "Cold"), ("warmer", "Warm")):
        value("Pc", f"Slope{tag}", tex_signed(s1.loc[side, "slope"], 2))
        value("Pc", f"Slope{tag}Lo", tex_signed(s1.loc[side, "lo"], 2))
        value("Pc", f"Slope{tag}Hi", tex_signed(s1.loc[side, "hi"], 2))
    value("Pc", "RsqPct", tex_num(100 * slopes[slopes.side == "all"].r2.max(), 1))
    value("Pc", "Cells", f"{int(s1.loc['all', 'cells']):,}")
    cold = lead1.iloc[0]
    value("Pc", "SnapError", tex_signed(cold["mean"], 1))
    value("Pc", "SnapCells", str(int(cold.cells)))
    pick = paired.set_index(["model", "lead"])
    for model, tag in (("slope", "Slope"), ("level", "Level"), ("full", "Full")):
        for lead, word in ((1, "One"), (14, "Fourteen")):
            r = pick.loc[(model, lead)]
            value("Pc", f"{tag}{word}", tex_signed(r.change, 2))
            value("Pc", f"{tag}{word}Lo", tex_signed(r.lo, 2))
            value("Pc", f"{tag}{word}Hi", tex_signed(r.hi, 2))
    worst = paired[paired.model.isin(["level", "site", "temp", "full"])]
    value("Pc", "WorstMin", tex_signed(worst.change.min(), 2))
    value("Pc", "WorstMax", tex_signed(worst.change.max(), 2))
    # Second confirmation: Chronos-2 with a temperature input against Chronos-2 on load alone.
    c2 = pd.read_csv(STUDY / "paired.csv")
    c2 = c2[(c2["sample"] == "scheduled") & (c2.reference == "chronos2_load")].set_index("model")
    for model, tag in (("chronos2_temp_only", "TempInput"), ("chronos2_weather", "WeatherInput")):
        value("Pc", tag, tex_signed(c2.loc[model, "change_pp"], 2))
        value("Pc", f"{tag}Lo", tex_signed(c2.loc[model, "lo"], 2))
        value("Pc", f"{tag}Hi", tex_signed(c2.loc[model, "hi"], 2))


def calendar_explain():
    """Daily import over Christmas 2025 and the half-hour profile of bank holidays, Sundays and
    weekdays in the test year, all-site means of each site's import as % of its weekday mean. The
    meter stamps are local wall time (UTC label), so they are read without conversion."""
    sys.path.insert(0, str(ROOT / "code/scripts/hospital_forecast"))
    from design import load

    from sense_energy.experiments.features import _holiday_set

    _, keys, arrays = load("main")
    y = pd.DataFrame(arrays["y"])
    # The meter stamps are local wall time with a UTC label: read them as they are.
    wall = pd.DatetimeIndex(pd.to_datetime(arrays["utc"]))
    wall = wall.tz_localize(None) if wall.tz is not None else wall
    day = pd.DatetimeIndex(wall.normalize())
    holidays = pd.DatetimeIndex(pd.to_datetime(sorted(_holiday_set(range(2022, 2028)))))
    daily = y.groupby(day).sum(min_count=40)
    bank_day = daily.index.isin(holidays)
    christmas = ((daily.index.month == 12) & (daily.index.day >= 24)) | (
        (daily.index.month == 1) & (daily.index.day == 1)
    )
    # Ordinary weekdays: Monday to Friday outside bank holidays and 24 December to 1 January.
    weekday = (daily.index.dayofweek < 5) & ~bank_day & ~christmas
    test = (daily.index >= "2025-06-01") & (daily.index <= "2026-05-31")
    base = daily[weekday & test].mean()
    # Christmas window: base on the ordinary weekdays of the same window (winter runs high).
    span = (daily.index >= "2025-12-01") & (daily.index <= "2026-01-11")
    window = (100 * daily[span] / daily[span & weekday].mean()).mean(axis=1)
    xmas = ((window.index.month == 12) & (window.index.day >= 24)) | (
        (window.index.month == 1) & (window.index.day == 1)
    )
    kind = np.where(
        window.index.isin(holidays) | xmas,
        "flag",
        np.where(window.index.dayofweek >= 5, "weekend", "weekday"),
    )

    slot = pd.Series(np.asarray(wall.hour * 2 + wall.minute // 30), index=y.index)
    in_test = pd.Series((day >= "2025-06-01") & (day <= "2026-05-31"), index=y.index)
    dow = pd.Series(day.dayofweek, index=y.index)
    bank = pd.Series(day.isin(holidays), index=y.index)
    xmas_hh = pd.Series(
        ((day.month == 12) & (day.day >= 24)) | ((day.month == 1) & (day.day == 1)), index=y.index
    )
    groups = {
        "weekday": in_test & (dow < 5) & ~bank & ~xmas_hh,
        "Sunday": in_test & (dow == 6) & ~bank & ~xmas_hh,
        "bank holiday": in_test & bank,
    }
    half_base = base / 48
    profiles = {
        k: (100 * y[m].groupby(slot[m]).mean() / half_base).mean(axis=1) for k, m in groups.items()
    }

    fig = canvas()
    heading(fig, 0.0, "Daily import, 1 December 2025 to 11 January 2026, % of a weekday")
    heading(fig, 0.56, "Half-hourly import in the test year, % of a weekday")
    ax = fig.add_axes([0.065, 0.3, 0.44, 0.56])
    colors = {"weekday": style.BLUE, "weekend": style.MID_GREY, "flag": style.ORANGE}
    labels = {
        "weekday": "weekday",
        "weekend": "Saturday or Sunday",
        "flag": "bank holiday or 24 Dec to 1 Jan",
    }
    ax.plot(window.index, window, color=style.STONE, lw=0.8, zorder=1)
    for k in ("weekday", "weekend", "flag"):
        m = kind == k
        ax.plot(window.index[m], window[m], "o", ms=3.0, color=colors[k], label=labels[k], zorder=2)
    ax.set_ylim(70, 115)
    ax.set_xticks(
        pd.to_datetime(["2025-12-01", "2025-12-15", "2026-01-01"]), ["1 Dec", "15 Dec", "1 Jan"]
    )
    ax.grid(axis="y")
    clean(ax)
    ax.legend(
        loc="upper center",
        bbox_to_anchor=(0.5, -0.14),
        ncol=3,
        frameon=False,
        fontsize=5.8,
        handlelength=1.0,
        columnspacing=0.8,
        handletextpad=0.3,
    )

    ax2 = fig.add_axes([0.6, 0.3, 0.38, 0.56])
    line = {"weekday": style.BLUE, "Sunday": style.MID_GREY, "bank holiday": style.ORANGE}
    for k, prof in profiles.items():
        ax2.plot(np.arange(48) / 2 + 0.25, prof, color=line[k], lw=1.3, label=k)
    ax2.set_xlim(0, 24)
    ax2.set_xticks([0, 6, 12, 18, 24], ["00", "06", "12", "18", "24"])
    ax2.set_xlabel("Hour of the day", fontsize=6.2)
    ax2.set_ylim(60, 140)
    ax2.grid(axis="y")
    clean(ax2)
    ax2.legend(
        loc="upper center",
        bbox_to_anchor=(0.5, -0.3),
        ncol=3,
        frameon=False,
        fontsize=5.8,
        handlelength=1.2,
        columnspacing=0.8,
        handletextpad=0.3,
    )
    fig.savefig(
        HERE / "figures/priors_calendar.pdf",
        metadata={"Title": "Bank holidays, Sundays and weekdays", "CreationDate": None},
    )
    plt.close(fig)
    pd.DataFrame(profiles).to_csv(CALENDAR / "figure_profiles.csv")
    window.rename("percent").to_frame().assign(kind=kind).to_csv(CALENDAR / "figure_christmas.csv")
    print("wrote figures/priors_calendar.pdf")
    day_mean = {k: float(v.mean()) for k, v in profiles.items()}
    value("Ph", "BankDay", tex_num(day_mean["bank holiday"], 0))
    value("Ph", "SundayDay", tex_num(day_mean["Sunday"], 0))
    noon = {k: float(v.iloc[20:30].mean()) for k, v in profiles.items()}
    value("Ph", "BankNoon", tex_num(noon["bank holiday"], 0))
    value("Ph", "SundayNoon", tex_num(noon["Sunday"], 0))
    value("Ph", "XmasLow", tex_num(window.min(), 0))
    between = window.loc[pd.to_datetime(["2025-12-29", "2025-12-30", "2025-12-31"])]
    holiday = window.loc[pd.to_datetime(["2025-12-25", "2025-12-26", "2026-01-01"])]
    value("Ph", "XmasBetweenLo", tex_num(between.min(), 0))
    value("Ph", "XmasBetweenHi", tex_num(between.max(), 0))
    value("Ph", "XmasHolidayLo", tex_num(holiday.min(), 0))
    value("Ph", "XmasHolidayHi", tex_num(holiday.max(), 0))
    value("Ph", "XmasEve", tex_num(window.loc["2025-12-24"], 0))


def holidays():
    """Bank holidays: Chronos-3 Large with and without a known holiday flag (special-day run)."""
    sys.path.insert(0, str(ROOT / "code/scripts/hospital_forecast"))
    from design import load

    scores = pd.read_csv(CALENDAR / "scores.csv").set_index(["group", "variant"])
    paired = pd.read_csv(CALENDAR / "paired.csv").set_index(["group", "variant", "reference"])
    with np.load(CALENDAR / "inputs.npz", allow_pickle=True) as a:
        a = {k: a[k] for k in a.files}
    _, _, arrays = load("main")
    wall = pd.DatetimeIndex(pd.to_datetime(arrays["utc"]))
    wall = wall.tz_localize(None) if wall.tz is not None else wall
    clock = np.asarray(wall.hour * 2 + wall.minute // 30)

    def medians(variant):
        grid = np.full((len(a["j"]), 50), np.nan)
        for path in sorted((CALENDAR / variant).glob("*.npz")):
            with np.load(path) as f:
                lo = int(f["lo"])
                grid[lo : lo + len(f["raw"])] = np.sort(f["raw"], axis=-1)[..., 6]
        return grid

    # Mean profile over the bank-holiday site-days, each scaled by the mean reading of its day,
    # against the wall-clock half-hour (the stored stamps are local time).
    rows = np.flatnonzero(a["group"] == 0)
    parts = []
    for name, grid in (("reading", None), ("uni", medians("uni")), ("flag", medians("flag"))):
        for i in rows:
            t = a["first"][i] + np.arange(a["n"][i])
            y = a["y"][t, a["j"][i]]
            if not np.isfinite(y).all() or y.mean() <= 0:
                continue
            v = y if grid is None else grid[i, : a["n"][i]]
            parts.append(pd.DataFrame(dict(series=name, slot=clock[t], value=100 * v / y.mean())))
    profile = pd.concat(parts).groupby(["series", "slot"]).value.mean().unstack("series")

    kinds = ["bank holiday", "day after a bank holiday", "Christmas period", "ordinary day"]
    labels = ["Bank\nholiday", "Day after a\nbank holiday", "Christmas\nperiod", "Ordinary\nday"]
    models = {
        "chronos2": ("Chronos-2", style.MID_GREY, "v"),
        "tree_calendar": ("tree-based model with calendar", style.TEAL, "s"),
        "uni": ("Chronos-3 Large", style.BLUE, "o"),
        "flag": ("Chronos-3 Large with flag", style.ORANGE, "D"),
    }
    fig = canvas()
    heading(fig, 0.0, "Seven bank holidays: import, % of the day's mean reading")
    heading(fig, 0.54, "Site-scaled CRPS one day ahead, %")
    ax = fig.add_axes([0.065, 0.3, 0.41, 0.56])
    hours = profile.index / 2 + 0.25
    ax.plot(hours, profile["reading"], color="black", lw=1.2, label="reading")
    ax.plot(hours, profile["uni"], color=style.BLUE, lw=1.2, label="Chronos-3 Large")
    ax.plot(hours, profile["flag"], color=style.ORANGE, lw=1.2, label="with holiday flag")
    ax.set_xlim(0, 24)
    ax.set_xticks([0, 6, 12, 18, 24], ["00", "06", "12", "18", "24"])
    ax.set_xlabel("Hour of the day", fontsize=6.2)
    ax.grid(axis="y")
    clean(ax)
    ax.legend(
        loc="upper center",
        bbox_to_anchor=(0.5, -0.3),
        ncol=3,
        frameon=False,
        fontsize=5.8,
        handlelength=1.2,
        columnspacing=0.8,
        handletextpad=0.3,
    )

    ax2 = fig.add_axes([0.6, 0.3, 0.38, 0.56])
    offsets = np.linspace(-0.27, 0.27, len(models))
    for (key, (label, color, marker)), dx in zip(models.items(), offsets):  # noqa: B905
        ax2.plot(
            np.arange(len(kinds)) + dx,
            [scores.loc[(k, key), "crps"] for k in kinds],
            marker,
            ms=3.4,
            color=color,
            label=label,
        )
    ax2.set_xticks(range(len(kinds)), labels, fontsize=5.6)
    ax2.set_ylim(0, 20)
    ax2.grid(axis="y")
    clean(ax2)
    fig.legend(
        *ax2.get_legend_handles_labels(),
        loc="upper center",
        bbox_to_anchor=(0.78, 0.115),
        ncol=2,
        frameon=False,
        fontsize=5.6,
        handlelength=1.0,
        columnspacing=0.8,
        handletextpad=0.3,
    )
    fig.savefig(
        HERE / "figures/priors_holidays.pdf",
        metadata={"Title": "Bank holidays with a known holiday flag", "CreationDate": None},
    )
    plt.close(fig)
    profile.to_csv(CALENDAR / "figure_holiday_profile.csv")
    print("wrote figures/priors_holidays.pdf")

    hol = "bank holiday"
    for key, tag in (
        ("uni", "Uni"),
        ("flag", "Flag"),
        ("tree_calendar", "Tree"),
        ("chronos2", "ChronosTwo"),
        ("sunday", "Sunday"),
    ):
        value("Ph", f"Hol{tag}", tex_num(scores.loc[(hol, key), "crps"], 1))
        value("Ph", f"Hol{tag}Bias", tex_signed(scores.loc[(hol, key), "bias"], 1))
    value("Ph", "OrdUni", tex_num(scores.loc[("ordinary day", "uni"), "crps"], 1))
    value("Ph", "HolRows", str(int(scores.loc[(hol, "uni"), "rows"])))
    for (group, variant, ref), tag in (
        ((hol, "flag", "uni"), "FlagGain"),
        ((hol, "sunday", "uni"), "SundayGain"),
        ((hol, "pool", "uni"), "PoolGain"),
        ((hol, "flag", "tree_calendar"), "FlagVsTree"),
        (("day after a bank holiday", "flag", "uni"), "AfterGain"),
        (("ordinary day", "flag", "uni"), "OrdGain"),
        (("Christmas period", "flag", "uni"), "XmasGain"),
    ):
        r = paired.loc[(group, variant, ref)]
        value("Ph", tag, tex_signed(r.change, 2 if abs(r.change) < 1 else 1))
        value("Ph", tag + "Lo", tex_signed(r.lo, 2 if abs(r.change) < 1 else 1))
        value("Ph", tag + "Hi", tex_signed(r.hi, 2 if abs(r.change) < 1 else 1))
    value("Ph", "FlagSites", tex_num(100 * paired.loc[(hol, "flag", "uni"), "sites_better"], 0))


def write_values():
    lines = ["% Written by figures_priors.py; do not edit."]
    lines += [f"\\newcommand{{\\{k}}}{{{v}}}" for k, v in sorted(VALUES.items())]
    (HERE / "priors_values.tex").write_text("\n".join(lines) + "\n")
    print("wrote priors_values.tex,", len(VALUES), "values")


def main():
    temperature()
    calendar_explain()
    holidays()
    write_values()


if __name__ == "__main__":
    main()
