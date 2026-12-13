"""Figures for the basics-first order of the deck.

rules_results       how the six reference rules perform at five leads
tree_explain        the calendar tree for the example day and the inputs it uses most
pretrained_explain  what a pre-trained model reads and what it returns, for the example day
winners             the best of the 16 benchmark forecasts for each score and lead
calendar_explain    import on each weekday and on bank holidays in the training period

Writes the PDFs to figures/ and the slide values to story_values.tex (macros \\Sx...).
The tree's input shares come from one refit of its median model at one day, with the
benchmark's rows, settings and seed; the script reports how close the refit is to the archive.
"""

import os

for _name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_name, "4")

import sys  # noqa: E402
from pathlib import Path  # noqa: E402

import lightgbm as lgb  # noqa: E402
import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Patch  # noqa: E402

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import figures_explain_benchmark as fx  # noqa: E402
from classic_benchmark import benchmark_grids  # noqa: E402
from horizon_baselines import SEED, TRAIN_LIMIT, features, manifest  # noqa: E402

from sense_energy.experiments.features import _holiday_set  # noqa: E402

style = fx.style
CLASSIC = fx.STUDY / "classic_benchmark"
LEADS = fx.LEADS
VALUES = {}
THREADS = 4

#: The 16 forecasts of the benchmark table, with short names for the deck.
BENCHMARK = {
    "last_reading": "Last reading",
    "climatology": "Site climatology",
    "weekly_persistence": "Weekly persistence",
    "weekly_analog": "12-week weekday median",
    "seasonal_ema": "Seasonal average",
    "seasonal_sarima": "Seasonal ARIMA",
    "lear": "LEAR model",
    "lgb_q_load": "Tree-based, meter only",
    "lgb_q_calendar": "Tree-based model",
    "chronos2_c8192": "Chronos-2",
    "chronos3_c32768": "Chronos-3 Base",
    "t0gamma_all_history": "T0-gamma",
    "timestral_c32768": "Timestral",
    "fixed_pair": "Tree-based and Chronos-2",
    "large_c672": "Chronos-3 Large, 14 days",
    "large_c32768": "Chronos-3 Large",
}


def value(name, text):
    assert name.isalpha(), name
    VALUES["Sx" + name] = text


def tex_signed(x, digits=1):
    x = round(float(x), digits) + 0.0  # no "-0.00"
    return f"{x:+.{digits}f}".replace("-", "$-$")


def fan(ax, hours, quantiles, levels, colour):
    """Shade the 5-95% and 25-75% ranges and draw the median."""

    def at(p):
        return quantiles[:, int(np.argmin(np.abs(levels - p)))]

    ax.fill_between(hours, at(0.05), at(0.95), color=colour, alpha=0.16, lw=0, step=None)
    ax.fill_between(hours, at(0.25), at(0.75), color=colour, alpha=0.34, lw=0)
    ax.plot(hours, at(0.5), color=colour, lw=1.15)


# ------------------------------------------------------------------------------------------
# Reference rules: results
# ------------------------------------------------------------------------------------------

RULES = [
    ("last_reading", "Last reading", style.MID_GREY, (0, (2, 1.5))),
    ("climatology", "Site climatology", style.ASH, (0, (4, 1.5))),
    ("weekly_analog", "12-week weekday median", style.BLUE, "-"),
    ("weekly_persistence", "Weekly persistence", style.CHARCOAL, "-"),
    ("seasonal_sarima", "Seasonal ARIMA", style.PURPLE, "-"),
    ("seasonal_ema", "Seasonal average", style.TEXT_ORANGE, "-"),
]


def rules_results():
    scores = pd.read_csv(CLASSIC / "scores.csv").set_index(["model", "lead"])
    proper = pd.read_csv(fx.SCORES / "scores.csv").set_index(["model", "lead"])
    paired = pd.read_csv(CLASSIC / "paired.csv").set_index(["model", "reference", "lead"])
    fig = fx.new_figure()

    # A: scaled CRPS at one day, all six rules.
    fx.heading(fig, 0.005, "Scaled CRPS at one day (%)")
    a = fig.add_axes([0.165, 0.17, 0.17, 0.68])
    order = sorted(RULES, key=lambda r: -scores.loc[(r[0], 1), "site_ncrps"])
    for k, (key, _label, colour, _) in enumerate(order):
        v = scores.loc[(key, 1), "site_ncrps"]
        a.barh(k, v, color=colour, height=0.62)
        a.text(v + 0.6, k, f"{v:.1f}", va="center", fontsize=6.0)
    a.set_yticks(range(len(order)), [r[1] for r in order], fontsize=6.0)
    a.tick_params(axis="y", length=0)
    a.set_xlim(0, 42)
    a.set_xticks([0, 10, 20, 30, 40])
    a.grid(axis="x")
    a.spines["left"].set_visible(False)

    # B: scaled CRPS by lead for the four closest rules.
    fx.heading(fig, 0.41, "Scaled CRPS by lead, four best rules (%)")
    b = fig.add_axes([0.44, 0.3, 0.25, 0.55])
    for key, label, colour, line in RULES[2:]:
        b.plot(
            LEADS,
            [scores.loc[(key, lead), "site_ncrps"] for lead in LEADS],
            color=colour,
            ls=line,
            marker="o",
            ms=2.6,
            lw=1.0,
            label=label,
        )
    b.set(xlim=(0.4, 14.6), xticks=LEADS, ylim=(13, 17.2), yticks=[13, 14, 15, 16, 17])
    b.set_xlabel("Days ahead", labelpad=1.5)
    b.grid(axis="y")
    b.legend(
        loc="upper center",
        bbox_to_anchor=(0.5, -0.28),
        ncol=2,
        fontsize=5.9,
        frameon=False,
        handlelength=1.5,
        columnspacing=1.0,
        labelspacing=0.3,
    )

    # C: coverage of the 80% interval at one day.
    fx.heading(fig, 0.75, "In the 80% interval, 1 day (%)")
    c = fig.add_axes([0.775, 0.17, 0.2, 0.68])
    for k, (key, _label, colour, _) in enumerate(order):
        v = proper.loc[(key, 1), "coverage80"]
        c.plot(v, k, "o", color=colour, ms=3.4)
        c.text(v + 1.2, k, f"{v:.1f}", va="center", fontsize=6.0)
    c.axvline(80, color=style.ASH, lw=0.7, ls=(0, (2.5, 1.8)))
    c.set_yticks(range(len(order)), [])
    c.tick_params(axis="y", length=0)
    c.set_xlim(58, 92)
    c.set_xticks([60, 70, 80, 90])
    c.grid(axis="x")
    c.spines["left"].set_visible(False)
    fx.save(fig, "rules_results", "Scores of the six reference rules")

    ema = scores.xs("seasonal_ema")
    value("EmaOne", f"{ema.loc[1, 'site_ncrps']:.1f}")
    value("EmaFourteen", f"{ema.loc[14, 'site_ncrps']:.1f}")
    value("PersistOne", f"{scores.loc[('weekly_persistence', 1), 'site_ncrps']:.1f}")
    value("LastOne", f"{scores.loc[('last_reading', 1), 'site_ncrps']:.1f}")
    value("ClimateOne", f"{scores.loc[('climatology', 1), 'site_ncrps']:.1f}")
    ratio = scores.loc[("last_reading", 1), "site_ncrps"] / ema.loc[1, "site_ncrps"]
    value("LastRatio", f"{ratio:.1f}")
    for lead, tag in ((1, "One"), (14, "Fourteen")):
        r = paired.loc[("seasonal_ema", "weekly_persistence", lead)]
        assert r.metric == "site_ncrps"
        value(f"EmaGain{tag}", f"{-r.change:.1f}")
        value(f"EmaGain{tag}Lo", f"{-r.hi:.1f}")
        value(f"EmaGain{tag}Hi", f"{-r.lo:.1f}")
    for key, tag in (
        ("weekly_persistence", "Persist"),
        ("seasonal_ema", "Ema"),
        ("last_reading", "Last"),
        ("weekly_analog", "Analog"),
        ("climatology", "Climate"),
    ):
        value(f"Cover{tag}", f"{proper.loc[(key, 1), 'coverage80']:.1f}")


# ------------------------------------------------------------------------------------------
# The calendar tree
# ------------------------------------------------------------------------------------------

GROUPS = [
    ("Same half-hour, 1 to 4 weeks before", lambda c: c.startswith("available_lag_336")),
    ("Same half-hour, 1 and 2 days before", lambda c: c.startswith("available_lag_48")),
    (
        "Last reading, 6-hour and 1-day means",
        lambda c: c in ("last_reading", "mean_last_6h", "mean_last_day"),
    ),
    ("Site size (weekly mean)", lambda c: c == "log_weekly_level"),
    ("Time of day", lambda c: c.startswith("clock")),
    ("Weekday", lambda c: c.startswith("weekday")),
    ("Bank holiday", lambda c: c == "holiday"),
    ("Lead in half-hours", lambda c: c == "lead_halfhours"),
]


def tree_shares(s):
    """Refit the median model of the calendar tree at one day; gain share of each input group."""
    frame = manifest("main", s.keys, s.arrays, 1, s.out)
    x, _, scale, y, valid = features(frame, s.arrays)
    split = np.repeat(frame.split.to_numpy(), 50)
    ok = valid & np.isfinite(y)
    train = np.flatnonzero((split == "train") & ok)
    used = (
        np.sort(np.random.default_rng(SEED).choice(train, TRAIN_LIMIT, replace=False))
        if len(train) > TRAIN_LIMIT
        else train
    )
    val = (split == "validation") & ok
    model = lgb.LGBMRegressor(
        objective="quantile",
        alpha=0.5,
        n_estimators=275,
        num_leaves=31,
        min_child_samples=60,
        max_bin=127,
        learning_rate=0.06,
        random_state=SEED,
        n_jobs=THREADS,
        deterministic=True,
        force_col_wise=True,
        verbosity=-1,
    )
    model.fit(
        x.iloc[used],
        y[used] / scale[used],
        eval_set=[(x.loc[val], y[val] / scale[val])],
        eval_metric="quantile",
        callbacks=[lgb.early_stopping(22, verbose=False)],
    )
    gain = pd.Series(model.booster_.feature_importance("gain"), index=x.columns)
    shares = {
        label: 100 * gain[[c for c in gain.index if rule(c)]].sum() / gain.sum()
        for label, rule in GROUPS
    }
    assert abs(sum(shares.values()) - 100) < 1e-6
    # Agreement of the refit with the archived median on the test rows of the panel.
    test = split == "test"
    refit = (model.predict(x.loc[test]) * scale[test]).reshape(-1, 50)
    archived = np.load(fx.STUDY / "horizons/d01/lgb_q_calendar.npy", mmap_mode="r")[..., fx.MED]
    rows = frame.loc[frame.split.eq("test")].reset_index(drop=True)
    np.testing.assert_array_equal(rows[["day", "site"]], s.test[["day", "site"]])
    mask = s.panel.mask
    gap = np.abs(np.maximum(refit, 0)[mask] - archived[mask]).mean() / archived[mask].mean()
    print(f"refit median vs archive: mean absolute gap {100 * gap:.2f}% of mean forecast")
    return shares, len(used), model.best_iteration_, 100 * gap


def tree_explain(s):
    _, grids = next(benchmark_grids(s.out, s.keys, s.arrays, s.test, [1]))
    i = s.row.name
    q = s.h * np.asarray(grids["lgb_q_calendar"][i, :48], dtype=float)
    hours = np.arange(48) / 2
    observed = s.target.meter.to_numpy()
    shares, rows, trees, gap = tree_shares(s)

    fig = fx.new_figure()
    fx.heading(fig, 0.005, "Tree-based model, forecast for the example day")
    a = fig.add_axes([0.065, 0.2, 0.3, 0.66])
    fan(a, hours, q, np.asarray(fx.LEVELS, dtype=float), style.TEXT_TEAL)
    a.plot(hours, observed, color=style.CHARCOAL, lw=0.85)
    fx.hour_axis(a)
    a.set_ylim(35, 200)
    a.set_yticks([50, 100, 150])
    a.set_ylabel("Import (% of site training mean)", labelpad=1.5)
    a.set_xlabel("Hour of the target day", labelpad=1.5)
    a.legend(
        [
            Line2D([], [], color=style.TEXT_TEAL, lw=1.2),
            Patch(color=style.TEXT_TEAL, alpha=0.34, lw=0),
            Patch(color=style.TEXT_TEAL, alpha=0.16, lw=0),
            Line2D([], [], color=style.CHARCOAL, lw=1.0),
        ],
        ["Median", "25th to 75th percentile", "5th to 95th percentile", "Meter readings"],
        loc="upper left",
        fontsize=5.6,
        frameon=False,
        handlelength=1.4,
        ncol=2,
        columnspacing=1.0,
    )

    fx.heading(fig, 0.47, "Share of the median model's gain from each input group, one day")
    b = fig.add_axes([0.74, 0.2, 0.2, 0.66])
    labels = list(shares)
    for k, label in enumerate(labels):
        colour = style.TEXT_TEAL if k < 4 else style.BLUE
        b.barh(k, shares[label], color=colour, height=0.62)
        b.text(shares[label] + 1, k, f"{shares[label]:.1f}", va="center", fontsize=6.0)
    b.set_yticks(range(len(labels)), labels, fontsize=6.0)
    b.invert_yaxis()
    b.tick_params(axis="y", length=0)
    top = max(shares.values())
    b.set_xlim(0, top * 1.25)
    b.set_xlabel("% of total gain", labelpad=1.5)
    b.grid(axis="x")
    b.spines["left"].set_visible(False)
    fx.save(fig, "tree_explain", "The calendar tree for the example day and its inputs")

    value("TreeDayMae", f"{np.mean(np.abs(observed - q[:, fx.MED])):.1f}")
    value("TreeRows", f"{rows:,}")
    value("TreeTrees", f"{trees}")
    value("TreeRefitGap", f"{gap:.1f}")
    value("TreeWeeksShare", f"{shares[labels[0]]:.0f}")
    value("TreeDaysShare", f"{shares[labels[1]]:.0f}")
    value("TreeRecentShare", f"{shares[labels[2]]:.0f}")
    value("TreeCalendarShare", f"{shares[labels[4]] + shares[labels[5]] + shares[labels[6]]:.0f}")
    value("TreeHolidayShare", f"{shares[labels[6]]:.1f}")
    return shares


# ------------------------------------------------------------------------------------------
# Pre-trained models
# ------------------------------------------------------------------------------------------


def pretrained_explain(s):
    rows, levels, forecast = s.native_large(1)
    k = int(np.flatnonzero(rows == s.row.name)[0])
    q = s.h * np.asarray(forecast[k, :48], dtype=float)
    hours = np.arange(48) / 2
    observed = s.target.meter.to_numpy()
    last = int(s.row["last"])
    context = 32_768
    start = last + 1 - context
    series = s.h * s.arrays["hist"][max(start, 0) : last + 1, s.j]
    days = series[: len(series) // 48 * 48].reshape(-1, 48).mean(axis=1)
    x_days = (np.arange(len(days)) - len(days)) / 365.25 * 12  # months before the issue

    fig = fx.new_figure()
    fx.heading(fig, 0.005, "1. Input: past readings of the site only")
    a = fig.add_axes([0.065, 0.24, 0.36, 0.6])
    a.plot(x_days, days, color=fx.HISTORY_COLOR, lw=0.6)
    a.set_xlim(x_days[0] - 0.3, 0.3)
    a.set_ylim(40, 195)
    a.set_yticks([50, 100, 150])
    a.set_ylabel("Daily mean import (%)", labelpad=1.5)
    a.set_xlabel("Months before the issue", labelpad=1.5)
    a.grid(axis="y")
    for span, label, y, ha in (
        (32_768, "Chronos-3 and Timestral: 32,768 half-hours", 181, "left"),
        (8_192, "Chronos-2: 8,192 half-hours", 167, "right"),
    ):
        left = -span / 48 / 365.25 * 12
        a.annotate(
            "",
            xy=(left, y),
            xytext=(0, y),
            arrowprops=dict(arrowstyle="<->", lw=0.7, color=style.CHARCOAL, shrinkA=0, shrinkB=0),
        )
        a.text(left if ha == "left" else 0, y + 2.0, label, fontsize=5.6, va="bottom", ha=ha)

    fx.heading(fig, 0.47, "2. Pre-trained network")
    box = FancyBboxPatch(
        (0.465, 0.3),
        0.15,
        0.46,
        boxstyle="round,pad=0.01,rounding_size=0.02",
        transform=fig.transFigure,
        fc=style.SHELL,
        ec=style.STONE,
        lw=0.7,
    )
    fig.add_artist(box)
    fig.text(
        0.54,
        0.53,
        "Trained before\non many other\ntime series\n\nNo training\non our sites\n\n"
        "No weather or\ncalendar input",
        ha="center",
        va="center",
        fontsize=5.8,
        linespacing=1.15,
    )
    for x0, x1 in ((0.43, 0.46), (0.62, 0.655)):
        fig.add_artist(
            FancyArrowPatch(
                (x0, 0.53),
                (x1, 0.53),
                transform=fig.transFigure,
                arrowstyle="-|>",
                mutation_scale=7,
                lw=0.8,
                color=style.CHARCOAL,
            )
        )

    fx.heading(fig, 0.665, "3. Output: quantiles for each half-hour")
    c = fig.add_axes([0.71, 0.24, 0.27, 0.6])
    fan(c, hours, q, np.asarray(levels, dtype=float), style.TEXT_ORANGE)
    c.plot(hours, observed, color=style.CHARCOAL, lw=0.85)
    fx.hour_axis(c)
    c.set_ylim(35, 175)
    c.set_yticks([50, 100, 150])
    c.set_xlabel("Hour of the target day", labelpad=1.5)
    c.legend(
        [
            Line2D([], [], color=style.TEXT_ORANGE, lw=1.2),
            Patch(color=style.TEXT_ORANGE, alpha=0.34, lw=0),
            Patch(color=style.TEXT_ORANGE, alpha=0.16, lw=0),
            Line2D([], [], color=style.CHARCOAL, lw=1.0),
        ],
        ["Median", "25th to 75th", "5th to 95th", "Readings"],
        loc="upper left",
        fontsize=5.5,
        frameon=False,
        handlelength=1.3,
        ncol=2,
        columnspacing=0.8,
    )
    fx.save(fig, "pretrained_explain", "What a pre-trained model reads and returns")
    value(
        "LargeDayMae",
        f"{np.mean(np.abs(observed - q[:, int(np.argmin(np.abs(levels - 0.5)))])):.1f}",
    )
    value("ContextDays", f"{context / 48:.0f}")
    value("LargeLevels", f"{len(levels)}")


# ------------------------------------------------------------------------------------------
# The best forecast for each score
# ------------------------------------------------------------------------------------------

METRICS = [
    ("site_ncrps", "Scaled CRPS", False),
    ("site_nmae", "Scaled MAE", False),
    ("crps_kwh", "CRPS (kWh)", False),
    ("mae_kwh", "MAE of the median (kWh)", False),
    ("wis_kwh", "Weighted interval score", False),
    ("interval_score80_kwh", "80% interval score", False),
    ("p90_pinball_kwh", "90th percentile loss", False),
    ("brier", "Brier score, high demand", False),
    ("coverage80", "80% coverage, nearest to 80", True),
]
WINNER_COLOURS = {
    "large_c32768": ("#F6C7A9", style.TEXT_ORANGE),
    "chronos3_c32768": ("#C6D3F2", style.BLUE),
    "lgb_q_load": ("#BFE3E5", style.TEXT_TEAL),
    "lgb_q_calendar": ("#BFE3E5", style.TEXT_TEAL),
    "weekly_persistence": (style.STONE, style.CHARCOAL),
}


def winners():
    scores = pd.read_csv(fx.SCORES / "scores.csv")
    scores = scores.loc[scores.model.isin(BENCHMARK)]
    assert scores.model.nunique() == 16
    table = {}
    for metric, _, coverage in METRICS:
        t = scores.pivot(index="model", columns="lead", values=metric)
        if coverage:
            t = (t - 80).abs()
        table[metric] = t.idxmin()
    fig = fx.new_figure()
    fx.heading(fig, 0.005, "Lowest score of the 16 forecasts, for each score and lead")
    ax = fig.add_axes([0.2, 0.06, 0.78, 0.78])
    ax.set_xlim(0, len(LEADS))
    ax.set_ylim(len(METRICS), 0)
    ax.axis("off")
    for c, lead in enumerate(LEADS):
        ax.text(
            c + 0.5,
            -0.25,
            "1 day" if lead == 1 else f"{lead} days",
            ha="center",
            fontsize=6.3,
            weight="bold",
        )
    for r, (metric, label, _) in enumerate(METRICS):
        fig.text(
            0.195,
            0.84 - (r + 0.5) / len(METRICS) * 0.78,
            label,
            ha="right",
            va="center",
            fontsize=6.2,
        )
        for c, lead in enumerate(LEADS):
            model = table[metric][lead]
            fill, ink = WINNER_COLOURS.get(model, (style.SHELL, style.CHARCOAL))
            ax.add_patch(plt.Rectangle((c + 0.03, r + 0.06), 0.94, 0.88, fc=fill, ec="none"))
            ax.text(
                c + 0.5,
                r + 0.5,
                BENCHMARK[model],
                ha="center",
                va="center",
                fontsize=6.0,
                color=ink,
            )
    fx.save(fig, "winners", "Best forecast for each score and lead")

    accuracy = [m for m, _, cov in METRICS if not cov]
    cells = sum(len(LEADS) for _ in accuracy)
    chronos = sum(
        table[m][lead] in ("large_c32768", "chronos3_c32768") for m in accuracy for lead in LEADS
    )
    large = sum(table[m][lead] == "large_c32768" for m in accuracy for lead in LEADS)
    value("WinCells", f"{cells}")
    for key, tag in (("large_c32768", "Large"), ("lgb_q_calendar", "Tree")):
        for lead, word in ((1, "One"), (14, "Fourteen")):
            v = scores.loc[scores.model.eq(key) & scores.lead.eq(lead), "site_ncrps"].item()
            value(f"{tag}Crps{word}", f"{v:.1f}")
    value("WinChronos", f"{chronos}")
    value("WinLarge", f"{large}")
    value("WinBase", f"{chronos - large}")
    cover = scores.loc[scores.lead.eq(1)].set_index("model").coverage80
    value("CoverBestOne", BENCHMARK[(cover - 80).abs().idxmin()])
    paired = pd.read_csv(fx.SCORES / "paired.csv").query("metric == 'site_ncrps'")
    paired = paired.set_index(["model", "reference", "lead"])
    for lead, tag in ((1, "One"), (14, "Fourteen")):
        r = paired.loc[("chronos3_c32768", "large_c32768", lead)]
        value(f"BaseMinusLarge{tag}", tex_signed(r.change, 2))
        value(f"BaseMinusLarge{tag}Lo", tex_signed(r.lo, 2))
        value(f"BaseMinusLarge{tag}Hi", tex_signed(r.hi, 2))
        others = paired.xs("large_c32768", level="reference").xs(lead, level="lead")
        others = others.loc[
            others.index.isin(BENCHMARK) & ~others.index.isin(["chronos3_c32768", "large_c672"])
        ]
        best = others.change.idxmin()
        value(f"NextName{tag}", BENCHMARK[best])
        value(f"NextGap{tag}", f"{others.loc[best, 'change']:.2f}")
        value(f"NextGap{tag}Lo", f"{others.loc[best, 'lo']:.2f}")
        value(f"NextGap{tag}Hi", f"{others.loc[best, 'hi']:.2f}")


# ------------------------------------------------------------------------------------------
# Calendar
# ------------------------------------------------------------------------------------------


def calendar_explain(s):
    clock = s.train_clock
    day = clock.tz_localize(None).normalize()
    slot = np.asarray(clock.hour * 2 + clock.minute // 30)
    holidays = pd.DatetimeIndex(pd.to_datetime(list(_holiday_set(range(2022, 2028)))))
    frame = pd.DataFrame(s.train)
    frame["day"], frame["slot"] = day, slot
    # Daily mean import of each site; complete local days only (46 to 50 readings).
    counts = frame.groupby("day").size()
    keep = counts.index[counts.between(46, 50)]
    daily = frame.drop(columns="slot").groupby("day").mean().loc[keep]
    complete = frame.drop(columns=["slot", "day"]).notna().groupby(frame.day).sum().loc[keep]
    daily = daily.where(complete >= 44)
    dates = daily.index
    is_holiday = dates.isin(holidays)
    weekday = dates.dayofweek
    ordinary = (weekday < 5) & ~is_holiday
    base = daily.loc[ordinary].mean()
    ratio = daily / base
    types = [
        (n, (weekday == d) & ~is_holiday)
        for d, n in enumerate(["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"])
    ]
    types.append(("Bank\nholiday", is_holiday & (weekday < 5)))
    site_means = pd.DataFrame({n: ratio.loc[m].mean() for n, m in types}) * 100
    median = site_means.median()
    lo, hi = site_means.quantile(0.25), site_means.quantile(0.75)

    # Half-hour profiles, each site scaled by its ordinary weekday daily mean.
    frame = frame.loc[frame.day.isin(keep)]
    scaled = frame.drop(columns=["day", "slot"]) / base.to_numpy()
    groups = {
        "Weekday": frame.day.dt.dayofweek.lt(5) & ~frame.day.isin(holidays),
        "Saturday": frame.day.dt.dayofweek.eq(5),
        "Sunday": frame.day.dt.dayofweek.eq(6),
        "Bank holiday": frame.day.dt.dayofweek.lt(5) & frame.day.isin(holidays),
    }
    profiles = {
        name: 100 * scaled.loc[m.to_numpy()].groupby(frame.slot[m].to_numpy()).mean().median(axis=1)
        for name, m in groups.items()
    }

    fig = fx.new_figure()
    fx.heading(fig, 0.005, "Daily import by type of day (% of an ordinary weekday)")
    a = fig.add_axes([0.07, 0.2, 0.4, 0.66])
    x = np.arange(len(types))
    colours = [style.BLUE] * 5 + [style.TEXT_ORANGE, style.TEXT_ORANGE, style.PURPLE]
    a.bar(x, median, color=colours, width=0.62)
    a.errorbar(
        x,
        median,
        yerr=[median - lo, hi - median],
        fmt="none",
        ecolor=style.CHARCOAL,
        lw=0.7,
        capsize=1.6,
    )
    for k, v in enumerate(median):
        a.text(k, 103, f"{v:.0f}", ha="center", fontsize=5.8)
    a.set_xticks(x, [n for n, _ in types], fontsize=6.0)
    a.set_ylim(60, 108)
    a.set_yticks([60, 70, 80, 90, 100])
    a.grid(axis="y")
    a.tick_params(axis="x", length=0)

    fx.heading(fig, 0.55, "Import by half-hour (% of the ordinary weekday mean)")
    b = fig.add_axes([0.6, 0.2, 0.37, 0.66])
    for (name, profile), colour in zip(
        profiles.items(),
        (style.BLUE, style.TEXT_ORANGE, style.TEXT_GOLD, style.PURPLE),
        strict=True,
    ):
        b.plot(profile.index / 2, profile.to_numpy(), color=colour, lw=1.0, label=name)
    fx.hour_axis(b)
    b.set_xlabel("Hour of the day", labelpad=1.5)
    b.set_ylim(50, 140)
    b.legend(loc="upper left", fontsize=5.7, frameon=False, handlelength=1.4, ncol=2)
    fx.save(fig, "calendar_explain", "Import on weekdays, weekends and bank holidays")

    value("CalSat", f"{100 - median['Sat']:.0f}")
    value("CalSun", f"{100 - median['Sun']:.0f}")
    value("CalHoliday", f"{100 - median['Bank' + chr(10) + 'holiday']:.0f}")
    value("CalHolidayDays", f"{int((is_holiday & (weekday < 5)).sum())}")
    value("CalSites", f"{site_means['Sun'].notna().sum()}")
    noon = profiles["Weekday"].loc[24] - profiles["Sunday"].loc[24]
    night = profiles["Weekday"].loc[4] - profiles["Sunday"].loc[4]
    value("CalNoonGap", f"{noon:.0f}")
    value("CalNightGap", f"{night:.0f}")
    print(median.round(1).to_dict(), "noon gap", round(noon, 1), "02:00 gap", round(night, 1))


def main():
    rules_results()
    winners()
    s = fx.Study()
    calendar_explain(s)
    pretrained_explain(s)
    tree_explain(s)
    text = "".join(f"\\newcommand{{\\{k}}}{{{v}}}\n" for k, v in sorted(VALUES.items()))
    (HERE / "story_values.tex").write_text(text)
    print(text)


if __name__ == "__main__":
    main()
