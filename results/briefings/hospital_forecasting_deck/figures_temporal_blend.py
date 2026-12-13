"""Chronos-3 on hourly meter readings, split into half-hours and blended with the native
half-hourly forecast (temporal hierarchies).

temporal_blend_explain   example site and day of the forecast task slide: half-hourly and hourly
                         readings before the issue, the native and the hourly-derived forecasts
                         of the target day, and the hourly forecast against the sum of the
                         native half-hourly medians for all scored cases
temporal_blend_results   change in site-scaled CRPS against the native half-hourly forecast for
                         each derived forecast and blend, with paired 95% intervals (14-day date
                         blocks), on half-hours and on clock-hour sums

Reads the cache of code/scripts/hospital_forecast/chronos3_temporal.py (results/experiments/
hospital_forecast/main/temporal_blend/) and writes the PDFs to figures/ and the slide values to
temporal_blend_values.tex (macros \\Tx...).
"""

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT / "code/scripts/deck"))
sys.path.insert(0, str(ROOT / "code/scripts/hospital_forecast"))
import _deck as style  # noqa: E402
from chronos3_temporal import DEST, native_grid, panel  # noqa: E402
from engineered_scores import SitePanel  # noqa: E402
from horizon_design import at_lead  # noqa: E402
from spatial import LEVELS  # noqa: E402
from verification_examples import example_day, training_meter  # noqa: E402

FAMILY = "base"
WIDTH, HEIGHT = 145.6, 53.0
VALUES = {}
NATIVE_COLOUR = style.TEXT_TEAL
HOURLY_COLOUR = style.BLUE


def value(name, text):
    assert name.isalpha(), name
    VALUES["Tx" + name] = text


def signed(x, digits=2):
    x = round(float(x), digits) + 0.0
    return f"{x:+.{digits}f}".replace("-", "$-$")


def save(fig, name, title):
    fig.savefig(HERE / f"figures/{name}.pdf", metadata={"Title": title, "CreationDate": None})
    plt.close(fig)
    print("wrote", name)


def heading(fig, x, text, y=0.975):
    fig.text(x, y, text, weight="bold", va="top", fontsize=6.9)


def explain():
    test, arrays, _ = panel()
    full = SitePanel(test, arrays)
    native, levels = native_grid(FAMILY, 1, len(test))
    lv = list(np.round(levels, 6))
    ids = [lv.index(round(v, 6)) for v in LEVELS]
    _, target, row, _ = example_day(test, arrays, full, np.nan_to_num(native[:, :, ids]))
    assert str(row.day.date()) == "2025-06-11", row.day
    _, train, _ = training_meter(arrays)
    h = 100 / np.nanmean(train[:, row.j])
    keys = at_lead(test, arrays, 1)
    first, last = int(keys.loc[row.name, "first"]), int(keys.loc[row.name, "last"])
    med, lo, hi = lv.index(0.5), lv.index(0.1), lv.index(0.9)
    with np.load(DEST / "raw/d01" / f"{FAMILY}_k2.npz") as a:
        pos = int(np.flatnonzero(a["row"] == row.name)[0])
        hour_med = a["forecast"][pos, :48:2, med]
    nat = native[row.name, :48]
    pair = nat[0::2, med] + nat[1::2, med]
    first_share = np.where(pair > 0, nat[0::2, med] / np.where(pair > 0, pair, 1), 0.5)
    derived = np.ravel(np.column_stack([first_share, 1 - first_share]) * hour_med[:, None])

    style.setup()
    fig = plt.figure(figsize=(WIDTH * style.MM, HEIGHT * style.MM))
    a = fig.add_axes([0.065, 0.39, 0.25, 0.47])
    b = fig.add_axes([0.385, 0.39, 0.27, 0.47])
    c = fig.add_axes([0.765, 0.39, 0.215, 0.47])
    # a: the last day of readings before the issue, half-hourly and hourly
    j = int(row.j)
    rows = np.arange(last - 22, last + 1)
    a.stairs(
        arrays["hist"][rows, j] * h,
        (np.append(rows, last + 1) - last - 1) / 2,
        baseline=None,
        color=style.MID_GREY,
        lw=0.8,
        label="Half-hourly readings",
    )
    b_last = (last - first + 1) // 2 - 1
    starts = first + 2 * np.arange(b_last - 10, b_last + 1)
    hourly = (arrays["hist"][starts, j] + arrays["hist"][starts + 1, j]) * h / 2
    a.stairs(
        hourly,
        (np.append(starts, starts[-1] + 2) - last - 1) / 2,
        baseline=None,
        color=HOURLY_COLOUR,
        lw=1.0,
        label="Hourly sums, halved",
    )
    a.set_xlim(-11.5, 0)
    a.set_xticks([-11.5, -8.5, -5.5, -2.5, 0], ["05:00", "08:00", "11:00", "14:00", "16:30"])
    a.set_xlabel("Issue day, local time")
    a.set_ylabel("% of the site's mean half-hour")
    gap = arrays["hist"][last, j] * h
    a.annotate(
        "16:00 to 16:30:\nnot in a whole hour",
        xy=(-0.25, gap),
        xytext=(-5.6, gap + 0.25 * (a.get_ylim()[1] - a.get_ylim()[0])),
        fontsize=5.6,
        color=style.ASH,
        arrowprops=dict(arrowstyle="-", color=style.ASH, lw=0.5),
    )
    heading(fig, 0.065, "a  Readings before the issue")
    a.legend(loc="upper left", bbox_to_anchor=(-0.03, -0.27), ncol=1, fontsize=5.8, frameon=False)
    # b: the target day
    hours = np.arange(49) / 2
    b.fill_between(
        hours,
        np.append(nat[:, lo], nat[-1, lo]) * h,
        np.append(nat[:, hi], nat[-1, hi]) * h,
        step="post",
        color=NATIVE_COLOUR,
        alpha=0.15,
        lw=0,
        label="_band",
    )
    b.stairs(
        nat[:, med] * h,
        hours,
        baseline=None,
        color=NATIVE_COLOUR,
        lw=1.0,
        label="_median",
    )
    b.stairs(
        derived * h,
        hours,
        baseline=None,
        color=HOURLY_COLOUR,
        lw=1.0,
        ls=(0, (2.5, 1.2)),
        label="Hourly forecast, split by half-hourly shares",
    )
    b.scatter(
        np.arange(48) / 2 + 0.25,
        target.meter,
        s=2.5,
        color=style.CHARCOAL,
        zorder=3,
        lw=0,
        label="Reading",
    )
    b.set_xlim(0, 24)
    b.set_xticks([0, 6, 12, 18, 24])
    b.set_xlabel("Hour of the target day")
    heading(fig, 0.385, "b  Target day, one day ahead")
    handles, labels = b.get_legend_handles_labels()
    both = (
        Patch(color=NATIVE_COLOUR, alpha=0.15, lw=0),
        Line2D([], [], color=NATIVE_COLOUR, lw=1.0),
    )
    b.legend(
        [both, *handles],
        ["Half-hourly forecast, median and 80% range", *labels],
        loc="upper left",
        bbox_to_anchor=(-0.03, -0.27),
        ncol=1,
        fontsize=5.8,
        frameon=False,
    )
    # c: hourly median against the sum of the two half-hourly medians, all scored cases
    bins = np.arange(-15, 15.5, 1.0)
    for lead, colour in ((1, style.BLUE), (14, style.TEXT_ORANGE)):
        path = DEST / f"raw/d{lead:02d}" / f"{FAMILY}_k2.npz"
        if not path.exists():
            continue
        grid, _ = native_grid(FAMILY, lead, len(test))
        with np.load(path) as raw:
            nat_pair = grid[raw["row"], :48:2, med] + grid[raw["row"], 1:48:2, med]
            hm = raw["forecast"][:, :48:2, med]
        diff = 100 * (hm / np.where(nat_pair > 0, nat_pair, np.nan) - 1)
        diff = diff[np.isfinite(diff)]
        c.hist(
            np.clip(diff, bins[0], bins[-1]),
            bins=bins,
            histtype="step",
            color=colour,
            lw=1.0,
            weights=np.full(len(diff), 100 / len(diff)),
            label=f"{lead} day{'s' if lead > 1 else ''} ahead",
        )
        tag = {1: "One", 14: "Fourteen"}[lead]
        value(f"DiffMedian{tag}", signed(np.median(diff), 1))
        value(f"WithinTwo{tag}", f"{np.mean(abs(diff) <= 2) * 100:.0f}")
        value(f"WithinFive{tag}", f"{np.mean(abs(diff) <= 5) * 100:.0f}")
    c.axvline(0, color=style.ASH, lw=0.6)
    c.set_xlim(bins[0], bins[-1])
    c.set_xlabel("Hourly median against the sum\nof two half-hourly medians (%)")
    c.set_ylabel("% of target hours")
    heading(fig, 0.72, "c  All scored hours")
    c.legend(loc="upper left", bbox_to_anchor=(-0.05, -0.42), ncol=1, fontsize=5.8, frameon=False)
    value("ExampleMaeNative", f"{np.mean(abs(nat[:, med] * h - target.meter)):.1f}")
    value("ExampleMaeHourly", f"{np.mean(abs(derived * h - target.meter)):.1f}")
    save(fig, "temporal_blend_explain", "Chronos-3 Base on hourly readings, split into half-hours")


#: Forecasts on the result figure (key in the score files, label, macro tag).
SHOWN = (
    ("hourly_share", "Hourly, split by half-hourly shares", "Share"),
    ("hourly_profile", "Hourly, split by the past profile", "Profile"),
    ("hourly_level", "Half-hourly, scaled to the hourly", "Level"),
    ("hourly_share_avg", "Mean of half-hourly and hourly split", "Avg"),
    ("hourly_share_rolling", "Blend weighted on earlier dates", "Rolling"),
    ("daily_share", "Daily total, split by half-hourly shares", "Daily"),
    ("daily_level", "Half-hourly, scaled to the daily total", "DailyLevel"),
    ("daily_level_avg", "Mean of half-hourly and daily-scaled", "DailyAvg"),
)
MARKERS = {1: ("o", style.BLUE), 14: ("s", style.TEXT_ORANGE)}
WORDS = {1: "One", 2: "Two", 7: "Seven", 14: "Fourteen"}


def pick(table, key, lead):
    return table[(table.forecast == key) & (table.lead == lead)]


def interval_rows(ax, table, keys, leads):
    for y, key in enumerate(keys):
        for i, lead in enumerate(leads):
            r = pick(table, key, lead)
            if r.empty:
                continue
            r = r.iloc[0]
            dy = (i - (len(leads) - 1) / 2) * 0.24
            mk, col = MARKERS[lead]
            ax.plot([r.lo, r.hi], [y + dy] * 2, color=col, lw=0.9, solid_capstyle="butt")
            ax.scatter(r.change, y + dy, marker=mk, s=9, color=col, zorder=3, lw=0)
    ax.set_ylim(len(keys) - 0.5, -0.5)
    ax.axvline(0, color=style.ASH, lw=0.6)
    ax.grid(axis="x", color=style.STONE, lw=0.4)
    for text, ha in (("← better ", "right"), (" worse →", "left")):
        ax.text(
            0,
            1.01,
            text,
            transform=ax.get_xaxis_transform(),
            ha=ha,
            va="bottom",
            fontsize=5.6,
            color=style.ASH,
        )


def results():
    paired = pd.read_csv(DEST / "scores" / f"{FAMILY}_paired.csv")
    scores = pd.read_csv(DEST / "scores" / f"{FAMILY}_scores.csv")
    crps = paired.query("metric == 'site_ncrps'")
    half = crps.query("target == 'half_hour'")
    hour = crps.query("target == 'hour'")
    leads = [ld for ld in (1, 14) if ld in set(crps.lead)]
    shown = [row for row in SHOWN if row[0] in set(half.forecast)]
    style.setup()
    fig = plt.figure(figsize=(WIDTH * style.MM, HEIGHT * style.MM))
    ax = fig.add_axes([0.255, 0.27, 0.36, 0.62])
    interval_rows(ax, half, [k for k, _, _ in shown], leads)
    ax.set_yticks(range(len(shown)), [label for _, label, _ in shown], fontsize=6.0)
    daily = [i for i, (key, _, _) in enumerate(shown) if key.startswith("daily")]
    if daily and daily[0] > 0:
        ax.axhline(daily[0] - 0.5, color=style.STONE, lw=0.6)
    ax.set_xlabel("Change in site-scaled CRPS against the\nhalf-hourly forecast (points)")
    heading(fig, 0.01, "a  Half-hours: each forecast minus the half-hourly forecast")
    bx = fig.add_axes([0.80, 0.27, 0.18, 0.62])
    hkeys = [("hourly", "Hourly forecast"), ("hourly_share_avg", "Mean of both")]
    interval_rows(bx, hour, [k for k, _ in hkeys], leads)
    bx.set_yticks(range(len(hkeys)), [label for _, label in hkeys], fontsize=6.0)
    bx.set_ylim(len(shown) - 0.5, -0.5)
    bx.set_xlabel("Change against the sum of\nhalf-hourly forecasts (points)")
    heading(fig, 0.655, "b  Hours: minus summed half-hourly")
    handles = [
        Line2D(
            [],
            [],
            marker=MARKERS[ld][0],
            color=MARKERS[ld][1],
            lw=0.9,
            ms=3,
            label=f"{ld} day{'s' if ld > 1 else ''} ahead",
        )
        for ld in leads
    ]
    fig.legend(
        handles=handles,
        loc="lower left",
        bbox_to_anchor=(0.01, 0.0),
        ncol=len(leads),
        fontsize=6.0,
        frameon=False,
    )
    save(fig, "temporal_blend_results", "Hourly and daily Chronos-3 Base forecasts and blends")

    for lead in leads:
        w = WORDS[lead]
        base = scores.query("lead == @lead and target == 'half_hour' and forecast == 'native'")
        base = base.iloc[0]
        value(f"Native{w}", f"{base.site_ncrps:.2f}")
        value(f"Readings{w}", f"{int(base.rows):,}")
        value(f"Dates{w}", f"{int(base.dates)}")
        value(f"Sites{w}", f"{int(base.sites)}")
        cases = np.load(DEST / f"d{lead:02d}" / f"{FAMILY}_{shown[0][0]}.npy", mmap_mode="r")
        value(f"Cases{w}", f"{int(np.isfinite(cases[:, 0, 0]).sum()):,}")
        for key, _, tag in shown + [
            ("hourly_profile_avg", "", "ProfileAvg"),
            ("hourly_level_avg", "", "LevelAvg"),
            ("daily_share_avg", "", "DailyShareAvg"),
        ]:
            r = pick(half, key, lead)
            if r.empty:
                continue
            r = r.iloc[0]
            value(f"{tag}{w}", signed(r.change))
            value(f"{tag}{w}Lo", signed(r.lo))
            value(f"{tag}{w}Hi", signed(r.hi))
        hb = scores.query("lead == @lead and target == 'hour' and forecast == 'native'")
        if len(hb):
            value(f"HourNative{w}", f"{hb.site_ncrps.iloc[0]:.2f}")
        for key, tag in (("hourly", "HourOnly"), ("hourly_share_avg", "HourAvg")):
            r = pick(hour, key, lead)
            if r.empty:
                continue
            r = r.iloc[0]
            value(f"{tag}{w}", signed(r.change))
            value(f"{tag}{w}Lo", signed(r.lo))
            value(f"{tag}{w}Hi", signed(r.hi))
        cov = scores.query("lead == @lead and target == 'half_hour'")
        cov = cov.drop_duplicates("forecast").set_index("forecast")
        value(f"CoverNative{w}", f"{cov.coverage80['native']:.0f}")
        if "hourly_share" in cov.index:
            value(f"CoverShare{w}", f"{cov.coverage80['hourly_share']:.0f}")
    weights = pd.read_csv(DEST / "scores" / f"{FAMILY}_weights.csv")
    for lead in leads:
        sel = weights.query("forecast == 'hourly_share' and lead == @lead and earlier_dates >= 4")
        value(f"WeightDates{WORDS[lead]}", f"{len(sel)}")
        if len(sel):
            value(f"WeightMax{WORDS[lead]}", f"{sel.weight.max():.1f}")


def write_values():
    lines = ["% Written by figures_temporal_blend.py; do not edit."]
    lines += [f"\\newcommand{{\\{k}}}{{{v}}}" for k, v in sorted(VALUES.items())]
    (HERE / "temporal_blend_values.tex").write_text("\n".join(lines) + "\n")
    print("wrote temporal_blend_values.tex with", len(VALUES), "values")


if __name__ == "__main__":
    explain()
    results()
    write_values()
