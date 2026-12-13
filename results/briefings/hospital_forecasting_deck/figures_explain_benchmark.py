"""Explainer figures for the benchmark and verification part of the hospital forecasting deck.

rules             how each reference rule builds its forecast for the example day
models            what LEAR, the trained tree and the pre-trained models read and issue
lear_explain      LEAR's forecast for the example day and the past readings it selects
errors_explain    signed errors, bias, MAE and RMSE on the example day; why we scale by site
peaks_explain     site and trust peaks; why the peak of the median forecast is too low
coverage_explain  80% intervals, coverage and how to read a reliability diagram
events_explain    high-demand events, event probabilities, warnings and the Brier score
brier             Brier skill at five leads and the reliability of event probabilities

All numbers for the slide text go to ``benchmark_explain_values.tex`` (macro prefix ``\\Bx``).
The example site and day are those of the method slide (first scheduled Wednesday with
complete records, site closest to the median training demand). Paired Brier intervals go to
``figures/brier_paired.csv``.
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
from matplotlib.patches import Patch, Rectangle
from matplotlib.ticker import NullLocator

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT / "code/scripts/deck"))
sys.path.insert(0, str(ROOT / "code/scripts/hospital_forecast"))
import _deck as style  # noqa: E402
from chronos3_peak import reference  # noqa: E402
from chronos3_verification import large_grid, probability_above  # noqa: E402
from classic_benchmark import benchmark_grids  # noqa: E402
from design import load  # noqa: E402
from engineered_scores import SitePanel  # noqa: E402
from horizon_baselines import weekly_history  # noqa: E402
from horizon_design import at_lead  # noqa: E402
from spatial import LEVELS  # noqa: E402
from verification_examples import example_day, training_meter  # noqa: E402

STUDY = ROOT / "results/experiments/hospital_forecast/main"
LEAR = STUDY / "lear"
SCORES = STUDY / "classic_benchmark/proper_scores"
HIERARCHY = STUDY / "chronos3/large/hierarchy/probabilistic"
PEAK_METHOD = "bu_site_days"  # coherent sums with each site's own past day (the deck's choice)
WIDTH, HEIGHT = 145.6, 52.6
LEADS = [1, 2, 3, 7, 14]
LO, MED, HI = 1, 6, 11  # 10th, 50th and 90th percentile columns of the 13 benchmark levels
VALUES = {}
RULE_COLOR = style.TEXT_ORANGE
HISTORY_COLOR = style.MID_GREY
MINUS = "−"


def new_figure():
    style.setup()
    return plt.figure(figsize=(WIDTH * style.MM, HEIGHT * style.MM))


def heading(fig, x, text, y=0.975, **kw):
    fig.text(x, y, text, weight="bold", va="top", fontsize=6.9, **kw)


def note(fig, x, y, text, **kw):
    fig.text(x, y, text, va="top", fontsize=6.0, color=style.ASH, **kw)


def save(fig, name, title):
    fig.savefig(HERE / f"figures/{name}.pdf", metadata={"Title": title, "CreationDate": None})
    plt.close(fig)
    print("wrote", name)


def value(name, text):
    assert name.isalpha(), name
    VALUES["Bx" + name] = text


def signed(x, digits=1):
    """Signed number with a typographic minus, for figures."""
    return f"{x:+.{digits}f}".replace("-", MINUS)


def tex_signed(x, digits=1):
    return f"{x:+.{digits}f}".replace("-", "$-$")


def hour_axis(ax, labels=True):
    ax.set_xlim(0, 24)
    ax.set_xticks([0, 6, 12, 18, 24])
    ax.set_xticklabels(["00", "06", "12", "18", "24"] if labels else [])
    ax.grid(axis="y")


class Study:
    """The common test panel, the example site-day and the Large day-ahead forecasts."""

    def __init__(self):
        self.out, self.keys, self.arrays = load("main")
        self.test = self.keys.loc[self.keys.split.eq("test")].reset_index(drop=True)
        self.panel = SitePanel(self.test, self.arrays)
        assert (len(self.panel.y), self.panel.ns, self.panel.dates) == (239703, 77, 69)
        self.grid = large_grid(self.out, 1, self.panel.mask)
        self.history, self.target, self.row, _ = example_day(
            self.test, self.arrays, self.panel, self.grid
        )
        assert str(self.row.day.date()) == "2025-06-11"
        self.local, self.train, self.train_clock = training_meter(self.arrays)
        self.means = np.nanmean(self.train, axis=0)
        self.threshold = np.nanquantile(self.train, 0.9, axis=0)
        self.j = int(self.row.j)
        self.h = 100 / self.means[self.j]  # kWh to % of the site's training mean
        self.t = int(self.row["first"]) + np.arange(48)

    def rows_of_site(self):
        """Scheduled test rows of the example site with 48 scored readings, in date order."""
        keep = self.test.j.eq(self.j) & (self.panel.mask.sum(axis=1) == 48)
        return self.test.loc[keep].sort_values("day")

    def native_large(self, lead):
        with np.load(STUDY / f"chronos3/native/d{lead:02d}/large_c32768.npz") as a:
            return a["row"], np.asarray(a["levels"], dtype=float), a["forecast"]


# ------------------------------------------------------------------------------------------
# Reference rules
# ------------------------------------------------------------------------------------------


def rules(s):
    _, grids = next(benchmark_grids(s.out, s.keys, s.arrays, s.test, [1]))
    i = s.row.name
    hist = s.arrays["hist"]
    t = s.t
    forecast = {name: s.h * grids[name][i, :48, MED] for name in grids}
    weeks = s.h * weekly_history(s.test.loc[[i]], s.arrays, 12)[0, :48]  # 48 x 12, newest first
    np.testing.assert_allclose(weeks[:, 0], s.h * hist[t - 336, s.j], rtol=1e-6)
    np.testing.assert_allclose(forecast["weekly_persistence"], weeks[:, 0], rtol=1e-5)
    np.testing.assert_allclose(forecast["weekly_analog"], np.median(weeks, axis=1), rtol=1e-5)
    choice = pd.read_csv(s.out / "horizons/d01/classical_validation.csv")
    chosen = choice.loc[choice.groupby("model").validation_site_nmae.idxmin()]
    half = float(chosen.set_index("model").configuration["seasonal_ema"])
    period = int(chosen.set_index("model").configuration["seasonal_sarima"])
    weights = 2 ** (-np.arange(8) / half)
    weights /= weights.sum()
    np.testing.assert_allclose(forecast["seasonal_ema"], weeks[:, :8] @ weights, rtol=1e-4)
    # Training days with the same local weekday, one row per day.
    clock = s.train_clock
    same = clock.dayofweek == s.row.day.dayofweek
    frame = pd.DataFrame(
        {
            "day": clock[same].tz_localize(None).normalize(),
            "slot": clock[same].hour * 2 + clock[same].minute // 30,
            "y": s.h * s.train[same, s.j],
        }
    )
    climate = frame.pivot_table(index="day", columns="slot", values="y", aggfunc="first")
    climate = climate.reindex(columns=range(48))
    # The scored climatology also counts the repeated hour of the autumn clock change.
    np.testing.assert_allclose(
        forecast["climatology"], np.nanmedian(climate.to_numpy(), axis=0), atol=1.0
    )
    last = int(s.row["last"])
    tuesday = np.arange(last - 7, last + 1)  # Tuesday 12:30 to the last reading before 16:30
    tuesday_hours = (tuesday - t[0]) / 2
    issue_hour = (last + 1 - t[0]) / 2
    observed = s.target.meter.to_numpy()
    hours = np.arange(48) / 2

    panels = [
        ("Last reading", "Repeat the last reading before the issue", "last_reading"),
        ("Site climatology", "Median of all same weekdays in training", "climatology"),
        ("Weekly persistence", "Copy the same day one week earlier", "weekly_persistence"),
        ("12-week weekday median", "Median of the last 12 same weekdays", "weekly_analog"),
        (
            "Seasonal exponential average",
            "Weighted mean of the last 8 same weekdays",
            "seasonal_ema",
        ),
        ("Seasonal ARIMA", "Last week, plus the latest change, which fades", "seasonal_sarima"),
    ]
    fig = new_figure()
    xs, width = [0.072, 0.388, 0.704], 0.268
    bottoms, height = [0.615, 0.165], 0.232
    mae = {}
    for k, (title, text, key) in enumerate(panels):
        x, y = xs[k % 3], bottoms[k // 3]
        fig.text(x - 0.004, y + height + 0.118, title, weight="bold", va="top", fontsize=6.6)
        fig.text(x - 0.004, y + height + 0.064, text, va="top", fontsize=5.9, color=style.ASH)
        ax = fig.add_axes([x, y, width, height])
        if key == "last_reading":
            ax.plot(tuesday_hours, s.h * s.arrays["y"][tuesday, s.j], color=style.CHARCOAL, lw=0.85)
            level = s.h * s.arrays["y"][last, s.j]
            ax.plot(
                [tuesday_hours[-1], 0], [level, level], color=RULE_COLOR, lw=0.7, ls=(0, (1.2, 1.2))
            )
            ax.scatter(tuesday_hours[-1], level, s=13, color=HISTORY_COLOR, zorder=4, lw=0)
            ax.axvline(issue_hour, color=style.ASH, lw=0.6, ls=(0, (2.5, 1.8)))
        elif key == "climatology":
            for series in climate.to_numpy():
                ax.plot(hours, series, color=HISTORY_COLOR, lw=0.25, alpha=0.18)
        elif key in ("weekly_persistence", "seasonal_sarima"):
            ax.plot(
                hours, weeks[:, 0], color=HISTORY_COLOR, lw=2.2, alpha=0.55, solid_capstyle="butt"
            )
        elif key == "weekly_analog":
            for w in range(12):
                ax.plot(hours, weeks[:, w], color=HISTORY_COLOR, lw=0.45, alpha=0.55)
        elif key == "seasonal_ema":
            for w in range(8):
                ax.plot(
                    hours,
                    weeks[:, w],
                    color=HISTORY_COLOR,
                    lw=0.6,
                    alpha=0.12 + 0.88 * weights[w] / weights[0],
                )
        ax.plot(hours, observed, color=style.CHARCOAL, lw=0.85)
        ax.plot(hours, forecast[key], color=RULE_COLOR, lw=1.15)
        mae[key] = np.mean(np.abs(observed - forecast[key]))
        if key == "last_reading":
            ax.set_xlim(-12, 24)
            ax.set_xticks([issue_hour, 0, 6, 12, 18, 24])
            ax.set_xticklabels(["16:30", "00", "06", "12", "18", "24"])
        else:
            ax.set_xlim(0, 24)
            ax.set_xticks([0, 6, 12, 18, 24])
            ax.set_xticklabels(["00", "06", "12", "18", "24"])
        ax.set_ylim(35, 175)
        ax.set_yticks([50, 100, 150])
        ax.tick_params(labelsize=5.7, pad=1.5)
        if k % 3:
            ax.set_yticklabels([])
        ax.grid(axis="y")
    fig.text(
        0.012,
        0.50,
        "Import (% of site training mean)",
        rotation=90,
        va="center",
        ha="center",
        fontsize=6.0,
    )
    handles = [
        Line2D([], [], color=HISTORY_COLOR, lw=1.4),
        Line2D([], [], color=RULE_COLOR, lw=1.3),
        Line2D([], [], color=style.CHARCOAL, lw=1.0),
    ]
    fig.legend(
        handles,
        ["Past readings that the rule uses", "Forecast from the rule", "Meter readings"],
        loc="lower center",
        bbox_to_anchor=(0.5, -0.012),
        ncol=3,
        fontsize=6.1,
        frameon=False,
        handlelength=1.6,
    )
    save(fig, "rules", "Six reference rules for the example day")
    value("HalfLife", f"{half:g}")
    value("SarimaPeriod", "weekly" if period == 336 else "daily")
    value("ClimateDays", f"{len(climate)}")
    for key, name in [
        ("last_reading", "Last"),
        ("climatology", "Climate"),
        ("weekly_persistence", "Weekly"),
        ("weekly_analog", "Analog"),
        ("seasonal_ema", "Ema"),
        ("seasonal_sarima", "Sarima"),
    ]:
        value(f"Rule{name}DayMae", f"{mae[key]:.1f}")
    return mae


# ------------------------------------------------------------------------------------------
# Learned models
# ------------------------------------------------------------------------------------------


def models(s):
    days = 1 / 48
    archive = STUDY / "chronos3"
    levels = {}
    for name, path in [
        ("chronos2", archive / "native/d01/chronos2_c8192.npz"),
        ("chronos3", archive / "native/d01/large_c32768.npz"),
        ("timestral", archive / "rival_endpoints/d01/timestral_c32768_native.npz"),
        ("t0", archive / "rival_endpoints/d01/t0gamma_all_history_native.npz"),
    ]:
        with np.load(path) as a:
            levels[name] = np.asarray(a["levels"], dtype=float)
    assert len(levels["chronos2"]) == len(levels["timestral"]) == len(levels["t0"]) == 21
    assert len(levels["chronos3"]) == 103
    # T0-gamma read each site's full available history; the run record gives its range.
    run = json.loads((archive / "rival_endpoints/d01/t0gamma_all_history.json").read_text())
    t0_lo, t0_hi = int(run["steps_min"]), int(run["steps_max"])
    assert (t0_lo, t0_hi) == (38191, 59839), (t0_lo, t0_hi)
    with open(archive / "large/d01/large_c32768_run.json") as f:
        parameters = json.load(f)["parameters"]
    lear = pd.read_csv(LEAR / "fit_summary.csv").query("lead == 1")
    lear_days = int(lear.loc[lear.window.eq("all"), "mean_days"].round().item())
    rows = [
        # label, note, history (half-hours), history max, levels, colour
        (
            "LEAR model",
            "fitted at every issue",
            56 * 48,
            lear_days * 48,
            np.array(LEVELS),
            style.TEAL,
        ),
        ("Tree-based model", "fitted to our sites", 4 * 336, None, np.array(LEVELS), style.TEAL),
        ("Chronos-2", "foundation model", 8192, None, levels["chronos2"], style.BLUE),
        ("Chronos-3 Base", "foundation model", 32768, None, levels["chronos3"], style.BLUE),
        ("Chronos-3 Large", "foundation model", 32768, None, levels["chronos3"], style.BLUE),
        ("Timestral", "foundation model", 32768, None, levels["timestral"], style.BLUE),
        ("T0-gamma", "foundation model", t0_lo, t0_hi, levels["t0"], style.BLUE),
    ]
    fig = new_figure()
    heading(fig, 0.005, "Past readings that each model reads at issue")
    heading(fig, 0.700, "Probability levels in each forecast")
    left = fig.add_axes([0.165, 0.17, 0.455, 0.69])
    right = fig.add_axes([0.705, 0.17, 0.235, 0.69])
    n = len(rows)
    for axis in (left, right):
        axis.set_ylim(-0.6, n - 0.4)
        axis.set_yticks([])
        axis.spines["left"].set_visible(False)
    label_at = left.get_yaxis_transform()
    for k, (label, kind, length, longest, lv, color) in enumerate(rows):
        y = n - 1 - k
        left.text(-0.355, y + 0.17, label, va="center", fontsize=6.4, transform=label_at)
        left.text(
            -0.355,
            y - 0.22,
            kind,
            va="center",
            fontsize=5.7,
            transform=label_at,
            color=style.TEXT_TEAL if k < 2 else style.ASH,
        )
        left.barh(y, length * days, height=0.5, color=color, lw=0)
        if longest:
            left.barh(
                y,
                (longest - length) * days,
                left=length * days,
                height=0.5,
                color="#8CD3D7" if k == 0 else style.LIGHT_BLUE,
                lw=0,
            )
            text = f"{length * days:,.0f} to {longest * days:,.0f} days"
            end = longest * days
        else:
            text = f"{length * days:,.0f} days"
            end = length * days
        left.text(end + 20, y, text, va="center", fontsize=6.0)
        right.plot(lv, np.full(len(lv), y), "|", ms=5.0, mew=0.55, color=color)
        right.text(1.05, y, f"{len(lv)}", va="center", fontsize=6.3)
    left.set_xlim(0, 1780)
    left.set_xticks([0, 365, 730, 1095])
    left.set_xticklabels(["0", "1 year", "2 years", "3 years"])
    left.grid(axis="x")
    right.set_xlim(0, 1)
    right.set_xticks([0, 0.5, 1])
    right.set_xticklabels(["0", "0.5", "1"])
    right.set_xlabel("Probability level", labelpad=1.5)
    fig.text(0.975, 0.895, "Levels", fontsize=6.0, color=style.ASH, ha="center", va="center")
    save(fig, "models", "History and output levels of the learned forecast models")
    value("ChronosTwoDays", f"{8192 * days:.0f}")
    value("FullDays", f"{32768 * days:.0f}")
    value("TzeroLoDays", f"{t0_lo * days:,.0f}")
    value("TzeroHiDays", f"{t0_hi * days:,.0f}")
    value("LargeParameters", f"{parameters / 1e9:.2f}")
    value("LearAllDays", f"{lear_days:,}")


# ------------------------------------------------------------------------------------------
# LEAR
# ------------------------------------------------------------------------------------------


def lear_explain(s):
    """LEAR's forecast for the example day and the share of fits that select each reading."""
    with np.load(LEAR / "points_d01.npz") as f:
        windows = f["windows"]
        each = s.h * f["test"][s.row.name, :, :48]  # 4 windows x 48 half-hours
        mean = s.h * f["ensemble_test"][s.row.name, :48]
    with np.load(LEAR / "selection.npz") as f:
        assert list(f["leads"])[0] == 1
        chosen, fits = f["chosen"][0].sum(axis=0), f["fits"][0].sum(axis=0)  # 48 x inputs, 48
        edges = f["block_edges"]
    share = 100 * chosen / fits[:, None]
    observed = s.target.meter.to_numpy()
    hours = np.arange(48) / 2
    grid = benchmark_grids(s.out, s.keys, s.arrays, s.test, [1])
    _, grids = next(grid)
    np.testing.assert_allclose(
        s.h * grids["lear"][s.row.name, :48, MED], np.maximum(mean, 0), rtol=1e-4, atol=1e-3
    )

    fig = new_figure()
    heading(fig, 0.005, "Forecast for the example day")
    a = fig.add_axes([0.065, 0.2, 0.27, 0.66])
    for w in range(len(windows)):
        a.plot(hours, each[w], color=HISTORY_COLOR, lw=0.6, alpha=0.75)
    a.plot(hours, observed, color=style.CHARCOAL, lw=0.85)
    a.plot(hours, mean, color=RULE_COLOR, lw=1.2)
    hour_axis(a)
    a.set_ylim(35, 175)
    a.set_yticks([50, 100, 150])
    a.set_ylabel("Import (% of site training mean)", labelpad=1.5)
    a.set_xlabel("Hour of the target day", labelpad=1.5)
    a.legend(
        [
            Line2D([], [], color=HISTORY_COLOR, lw=1.0),
            Line2D([], [], color=RULE_COLOR, lw=1.3),
            Line2D([], [], color=style.CHARCOAL, lw=1.0),
        ],
        ["Each of the four windows", "LEAR model: mean of the four", "Meter readings"],
        loc="upper left",
        fontsize=5.6,
        handlelength=1.5,
        frameon=False,
    )

    heading(fig, 0.42, "Share of models that use each past reading, one day ahead")
    names = [
        "Issue day,\nto 16:30",
        "Day before\nthe issue",
        "Two days\nbefore",
        "Same weekday,\nlast week",
    ]
    gap = 4
    blocks = [share[:, lo:hi] for lo, hi in edges[:4]]
    width = sum(b.shape[1] for b in blocks) + gap * 3
    image = np.full((48, width), np.nan)
    starts, x = [], 0
    for b in blocks:
        image[:, x : x + b.shape[1]] = b
        starts.append(x)
        x += b.shape[1] + gap
    h = fig.add_axes([0.47, 0.2, 0.42, 0.66])
    top = max(5, np.ceil(np.nanmax(image) / 10) * 10)
    cmap = plt.get_cmap("Blues").copy()
    cmap.set_bad("white")
    mesh = h.imshow(
        image,
        aspect="auto",
        origin="lower",
        cmap=cmap,
        vmin=0,
        vmax=top,
        extent=(0, width, 0, 24),
        interpolation="nearest",
    )
    h.set_xticks([st + b.shape[1] / 2 for st, b in zip(starts, blocks, strict=True)])
    h.set_xticklabels(names, fontsize=5.6)
    h.tick_params(axis="x", length=0, pad=2)
    h.set_yticks([0, 6, 12, 18, 24])
    h.set_yticklabels(["00", "06", "12", "18", "24"])
    h.set_ylabel("Target half-hour", labelpad=1.5)
    for side in ("top", "right", "bottom", "left"):
        h.spines[side].set_visible(False)
    bar = fig.add_axes([0.905, 0.2, 0.012, 0.66])
    cb = fig.colorbar(mesh, cax=bar)
    cb.outline.set_visible(False)
    cb.ax.tick_params(labelsize=5.4, length=1.5, pad=1)
    fig.text(0.925, 0.89, "% of models", fontsize=5.6, ha="center", va="bottom", color=style.ASH)
    save(fig, "lear_explain", "LEAR forecast for the example day and its selected inputs")

    summary = pd.read_csv(LEAR / "fit_summary.csv")
    one = summary.query("lead == 1").set_index("window")
    value("LearDayMae", f"{np.mean(np.abs(observed - mean)):.1f}")
    value("LearInputsShort", f"{one.loc['56', 'median_inputs']:.0f}")
    value("LearInputsAll", f"{one.loc['all', 'median_inputs']:.0f}")
    value("LearModels", f"{int(fits.sum()):,}")
    weekday = chosen[:, edges[4][0] : edges[4][0] + 7].sum() / (7 * fits.sum())
    value("LearWeekdayPct", f"{100 * weekday:.0f}")
    value("LearHolidayPct", f"{100 * chosen[:, edges[4][1] - 1].sum() / fits.sum():.0f}")
    lags = share[:, : edges[3][1]]
    value("LearSameWeekPct", f"{np.mean(np.diag(share[:, edges[3][0] : edges[3][1]])):.0f}")
    value("LearLagMeanPct", f"{np.mean(lags):.0f}")
    checks = summary.checks.sum()
    value("LearChecks", f"{int(checks):,}")
    value("LearCheckSame", f"{(summary.check_same_inputs_pct * summary.checks).sum() / checks:.0f}")
    lead_rows = summary.groupby("lead").first()
    value(
        "LearClippedPct",
        f"{100 * lead_rows.clipped_test.sum() / lead_rows.window_forecasts_test.sum():.2f}",
    )
    value("LearCpuHours", f"{lead_rows.cpu_seconds.sum() / 3600:.0f}")

    # Results: scaled CRPS and paired differences with 95% intervals from 14-day date blocks.
    scores = pd.read_csv(SCORES / "scores.csv").set_index(["model", "lead"])
    paired = pd.read_csv(SCORES / "paired.csv").query("model == 'lear' and metric == 'site_ncrps'")
    paired = paired.set_index(["reference", "lead"])
    for lead, tag in ((1, "One"), (14, "Fourteen")):
        value(f"LearCrps{tag}", f"{scores.loc[('lear', lead), 'site_ncrps']:.1f}")
        value(f"LearCover{tag}", f"{scores.loc[('lear', lead), 'coverage80']:.1f}")
        for ref, name in (("lgb_q_calendar", "Tree"), ("weekly_persistence", "Weekly")):
            row = paired.loc[(ref, lead)]
            value(f"LearVs{name}{tag}", tex_signed(row.change, 1))
            value(f"LearVs{name}{tag}Lo", tex_signed(row.lo, 1))
            value(f"LearVs{name}{tag}Hi", tex_signed(row.hi, 1))
    windows = pd.read_csv(LEAR / "window_paired.csv").set_index(["reference", "lead"])
    one_all = windows.loc[("window_all", 1)]
    value("LearVsAllOne", tex_signed(one_all.change, 1))
    value("LearVsAllOneLo", tex_signed(one_all.lo, 1))
    value("LearVsAllOneHi", tex_signed(one_all.hi, 1))
    window_mae = pd.read_csv(LEAR / "window_scores.csv").set_index(["forecast", "lead"])
    value("LearMaeOne", f"{window_mae.loc[('lear', 1), 'site_nmae']:.1f}")
    value("LearAllMaeOne", f"{window_mae.loc[('window_all', 1), 'site_nmae']:.1f}")
    lear_results(paired, windows)


def lear_results(paired, windows):
    """Paired differences of LEAR by lead, each with its 95% interval from 14-day date blocks."""
    fig = new_figure()
    x = np.arange(len(LEADS))
    panels = [
        (
            0.065,
            "LEAR minus a reference: site-scaled CRPS (points)",
            paired,
            (-5.2, 3.6),
            [
                ("lgb_q_calendar", "Tree-based model", style.TEXT_TEAL),
                ("weekly_persistence", "Weekly persistence", style.CHARCOAL),
            ],
        ),
        (
            0.56,
            "LEAR minus one window: site-scaled MAE (points)",
            windows,
            (-4.2, 2.4),
            [
                ("window_56", "56 days", style.LIGHT_BLUE),
                ("window_84", "84 days", style.BLUE),
                ("window_364", "364 days", style.TEXT_ORANGE),
                ("window_all", "All days", style.PURPLE),
            ],
        ),
    ]
    for left, title, table, limits, refs in panels:
        heading(fig, left - 0.055, title)
        ax = fig.add_axes([left, 0.36, 0.39, 0.5])
        offsets = np.linspace(-0.12, 0.12, len(refs)) if len(refs) > 1 else [0]
        for (ref, label, colour), dx in zip(refs, offsets, strict=True):
            rows = table.loc[ref].loc[LEADS]
            ax.errorbar(
                x + dx,
                rows.change,
                yerr=[rows.change - rows.lo, rows.hi - rows.change],
                fmt="o",
                ms=2.8,
                lw=0.9,
                capsize=1.6,
                color=colour,
                label=label,
            )
        ax.axhline(0, color=style.ASH, lw=0.7)
        ax.set_ylim(*limits)
        for y, va, text in ((0.97, "top", "↑ LEAR worse"), (0.03, "bottom", "↓ LEAR better")):
            ax.text(0.015, y, text, transform=ax.transAxes, va=va, fontsize=5.6, color=style.ASH)
        ax.set_xticks(x, [str(lead) for lead in LEADS])
        ax.set_xlim(-0.5, len(LEADS) - 0.5)
        ax.set_xlabel("Days ahead", labelpad=1.5)
        ax.grid(axis="y")
        ax.legend(
            loc="upper center",
            bbox_to_anchor=(0.5, -0.3),
            ncol=len(refs),
            fontsize=6.0,
            frameon=False,
            handlelength=1.2,
            columnspacing=1.2,
        )
    save(fig, "lear_results", "LEAR against the calendar tree, weekly persistence and its windows")


# ------------------------------------------------------------------------------------------
# Point errors
# ------------------------------------------------------------------------------------------


def errors(s):
    hours = np.arange(48) / 2
    observed = s.target.meter.to_numpy()
    median = s.target["median"].to_numpy()
    e = observed - median
    bias, mae, rmse = e.mean(), np.abs(e).mean(), np.sqrt(np.mean(e**2))
    fig = new_figure()
    heading(fig, 0.005, "Readings and median forecast for one day")
    top = fig.add_axes([0.075, 0.555, 0.43, 0.33])
    bottom = fig.add_axes([0.075, 0.13, 0.43, 0.29])
    top.plot(hours, observed, color=style.CHARCOAL, lw=0.95, label="Meter reading")
    top.plot(hours, median, color=style.BLUE, lw=1.2, label="Median forecast")
    hour_axis(top, labels=False)
    top.set_ylim(40, 130)
    top.set_yticks([50, 75, 100, 125])
    top.legend(loc="upper right", ncol=2, fontsize=5.9, handlelength=1.3, borderaxespad=0.1)
    up = e >= 0
    bottom.bar(
        hours[up] + 0.25,
        e[up],
        width=0.42,
        color=style.TEXT_ORANGE,
        lw=0,
        label="Reading above the forecast",
    )
    bottom.bar(
        hours[~up] + 0.25,
        e[~up],
        width=0.42,
        color=style.LIGHT_BLUE,
        lw=0,
        label="Reading below the forecast",
    )
    bottom.axhline(0, color=style.ASH, lw=0.6)
    hour_axis(bottom)
    bottom.set_ylim(-32, 22)
    bottom.set_yticks([-20, 0, 20])
    bottom.set_xlabel("Hour of the target day", labelpad=1.5)
    bottom.legend(
        loc="lower right",
        bbox_to_anchor=(1.0, 0.97),
        ncol=2,
        fontsize=5.8,
        handlelength=1.0,
        columnspacing=0.9,
        borderaxespad=0.0,
    )
    fig.text(
        0.012, 0.51, "% of site training mean", rotation=90, va="center", ha="center", fontsize=6.0
    )
    fig.text(
        0.035, 0.275, "Error", rotation=90, va="center", ha="center", fontsize=5.8, color=style.ASH
    )

    heading(fig, 0.585, "Three summaries of the errors on this day")
    note(
        fig,
        0.585,
        0.895,
        "Error $e_t$ = reading minus median forecast, for half-hour $t$.\n"
        "All values are in % of the site's training mean.",
    )
    for k, (name, formula, number) in enumerate(
        [
            ("Bias", r"$\frac{1}{n}\,\sum_t\, e_t$", signed(bias)),
            ("Mean absolute error", r"$\frac{1}{n}\,\sum_t\, |e_t|$", f"{mae:.1f}"),
            ("Root mean square error", r"$\sqrt{\frac{1}{n}\,\sum_t\, e_t^2}$", f"{rmse:.1f}"),
        ]
    ):
        y = 0.735 - 0.12 * k
        fig.text(0.585, y, name, fontsize=6.4, va="center")
        fig.text(0.865, y, formula, fontsize=7.0, va="center", ha="center")
        fig.text(0.985, y, number, fontsize=6.8, va="center", ha="right", weight="bold")
    heading(fig, 0.585, "Mean import at the 77 sites", y=0.405)
    note(
        fig,
        0.585,
        0.34,
        "The blue dot is the example site. To compare sites, we divide\n"
        "each site's errors by its mean.",
    )
    strip = fig.add_axes([0.595, 0.13, 0.385, 0.075])
    means = s.means[np.isfinite(s.means)]
    jitter = np.random.default_rng(413).uniform(-0.32, 0.32, len(means))
    strip.scatter(means, jitter, s=5, color=style.MID_GREY, lw=0)
    strip.scatter(s.means[s.j], 0, s=16, color=style.BLUE, lw=0, zorder=3)
    strip.set_xscale("log")
    strip.set_xlim(0.1, 1000)
    strip.set_ylim(-0.6, 0.6)
    strip.set_yticks([])
    strip.spines["left"].set_visible(False)
    strip.set_xticks([0.1, 1, 10, 100, 1000])
    strip.set_xticklabels(["0.1", "1", "10", "100", "1,000"])
    strip.xaxis.set_minor_locator(NullLocator())
    strip.set_xlabel("kWh for each half-hour (log scale)", labelpad=1.5)
    strip.tick_params(labelsize=5.8, pad=1.5)
    save(fig, "errors_explain", "Signed errors, bias, MAE and RMSE on the example day")
    value("DayBias", tex_signed(bias))
    value("DayMae", f"{mae:.1f}")
    value("DayRmse", f"{rmse:.1f}")
    value("SiteMeanMin", f"{means.min():.2f}")
    value("SiteMeanMax", f"{means.max():,.0f}")
    value("SiteMeanRatio", f"{means.max() / means.min():,.0f}")
    value("SiteMeanMedian", f"{np.median(means):.1f}")


# ------------------------------------------------------------------------------------------
# Daily peaks
# ------------------------------------------------------------------------------------------


def trust_days(s):
    """Site readings for every trust-day of the hierarchy benchmark (lead 1 roster)."""
    joint = reference().reset_index(drop=True)
    roster = pd.read_csv(s.out / "roster.csv").reset_index(names="j")
    roster = roster.loc[roster.organisation_name.isin(joint.group)]
    k = at_lead(s.test, s.arrays, 1)
    sites = (
        joint[["group", "day"]]
        .merge(
            roster[["organisation_name", "site", "j"]],
            left_on="group",
            right_on="organisation_name",
        )
        .merge(
            k.reset_index(names="site_row")[["day", "j", "site_row", "first", "n"]],
            on=["day", "j"],
            validate="one_to_one",
        )
    )
    assert (sites.n == 48).all()
    with np.load(HIERARCHY / "coherent_quantiles.npz", allow_pickle=True) as a:
        keys = pd.DataFrame(a["trust_keys"], columns=["group", "day"])
        median = a[f"trust_{PEAK_METHOD}"][:, :, MED].astype(float)
    np.testing.assert_array_equal(keys.group.to_numpy(), joint.group.to_numpy())
    np.testing.assert_array_equal(pd.to_datetime(keys.day).to_numpy(), joint.day.to_numpy())
    days = []
    for _, row in joint.iterrows():
        part = sites.loc[sites.group.eq(row.group) & sites.day.eq(row.day)].sort_values("j")
        steps = int(part["first"].iloc[0]) + np.arange(48)
        y = s.arrays["y"][steps[:, None], part.j.to_numpy()[None, :]].astype(float)
        assert np.isfinite(y).all() and y.shape[1] == row.sites
        days.append((row.group, row.day, part.j.to_numpy(), y))
    return joint, days, median


def peaks(s):
    joint, days, median = trust_days(s)
    with np.load(HIERARCHY / "trust_paths.npz") as a:
        paths = a[PEAK_METHOD].astype(float)
    assert paths.shape == (len(joint), 512, 48)
    excess, gap, below, above = [], [], [], []
    for case, (_, _, _, y) in enumerate(days):
        total = y.sum(axis=1)
        excess.append(y.max(axis=0).sum() / total.max() - 1)
        scenario_peaks = paths[case].max(axis=1)
        gap.append(1 - median[case].max() / np.median(scenario_peaks))
        below.append(median[case].max() < np.median(scenario_peaks))
        above.append(total.max() > median[case].max())
    excess, gap = 100 * np.array(excess), 100 * np.array(gap)
    # The first trust-day of the benchmark, as on the joint-forecast slides.
    case = int(joint.sort_values(["day", "group"]).index[0])
    _, day, js, y = days[case]
    unit = 100 / s.means[js].sum()
    total = unit * y.sum(axis=1)
    hours = np.arange(48) / 2

    fig = new_figure()
    heading(fig, 0.005, "Site peak: the largest half-hour")
    heading(fig, 0.338, "Trust peak: the largest trust total")
    heading(fig, 0.668, "Possible days and their peaks")
    a = fig.add_axes([0.075, 0.215, 0.235, 0.63])
    b = fig.add_axes([0.408, 0.215, 0.235, 0.63])
    c = fig.add_axes([0.738, 0.215, 0.19, 0.63])
    d = fig.add_axes([0.943, 0.215, 0.045, 0.63], sharey=c)

    observed = s.target.meter.to_numpy()
    p = int(observed.argmax())
    a.plot(hours, observed, color=style.CHARCOAL, lw=0.95)
    a.plot([hours[p], hours[p]], [35, observed[p]], color=style.ASH, lw=0.6, ls=(0, (2, 1.5)))
    a.plot([0, hours[p]], [observed[p], observed[p]], color=style.ASH, lw=0.6, ls=(0, (2, 1.5)))
    a.scatter(hours[p], observed[p], s=16, color=style.CHARCOAL, zorder=4, lw=0)
    clock = f"{int(hours[p]):02d}:{'30' if hours[p] % 1 else '00'}"
    a.text(hours[p] + 0.8, observed[p] + 3, f"Height {observed[p]:.1f}%", fontsize=6.0)
    a.text(hours[p] + 0.6, 38, f"Time {clock}", fontsize=6.0)
    hour_axis(a)
    a.set_ylim(35, 135)
    a.set_ylabel("% of site training mean", labelpad=1.5)
    a.set_xlabel("Hour of the day", labelpad=1.5)

    order = np.argsort(-y.max(axis=0))
    shares = unit * y[:, order]
    stack = np.cumsum(shares, axis=1)
    fills = [style.LIGHT_BLUE, "#B4C8EE", "#CBD9F3", "#DDE6F7", style.STONE, "#E8E7E5"]
    base = np.zeros(48)
    for col in range(shares.shape[1]):
        b.fill_between(
            hours, base, stack[:, col], color=fills[col % len(fills)], lw=0.3, edgecolor="white"
        )
        base = stack[:, col]
    site_peak_sum = unit * y.max(axis=0).sum()
    tp = int(total.argmax())
    b.plot(hours, total, color=style.CHARCOAL, lw=0.95)
    b.scatter(hours[tp], total[tp], s=16, color=style.CHARCOAL, zorder=4, lw=0)
    b.axhline(site_peak_sum, color=style.TEXT_ORANGE, lw=0.9, ls=(0, (3, 1.6)))
    b.text(
        0.4, site_peak_sum + 2.5, "Sum of the six site peaks", fontsize=5.9, color=style.TEXT_ORANGE
    )
    b.annotate(
        "Trust peak",
        xy=(hours[tp], total[tp]),
        xytext=(hours[tp] + 1.6, 66),
        fontsize=5.9,
        ha="left",
        va="center",
        bbox=dict(boxstyle="square,pad=0.15", fc="white", ec="none", alpha=0.8),
        arrowprops=dict(arrowstyle="-", lw=0.5, color=style.CHARCOAL, shrinkA=0, shrinkB=2),
    )
    hour_axis(b)
    b.set_ylim(0, 112)
    b.set_yticks([0, 25, 50, 75, 100])
    b.set_ylabel("% of trust training mean", labelpad=1.5)
    b.set_xlabel("Hour of the day", labelpad=1.5)

    scenario = 100 * paths[case] / s.means[js].sum()
    centre = 100 * median[case] / s.means[js].sum()
    rng = np.random.default_rng(413)
    for m in rng.choice(512, 12, replace=False):
        c.plot(hours, scenario[m], color=style.LIGHT_BLUE, lw=0.45, alpha=0.8)
        q = int(scenario[m].argmax())
        c.scatter(hours[q], scenario[m, q], s=5, color=style.BLUE, lw=0, alpha=0.85, zorder=3)
    c.plot(hours, total, color=style.CHARCOAL, lw=0.9)
    c.plot(hours, centre, color=style.BLUE, lw=1.3)
    mp = int(centre.argmax())
    c.scatter(hours[mp], centre[mp], s=20, color=style.BLUE, edgecolor="white", lw=0.5, zorder=5)
    c.scatter(hours[tp], total[tp], s=14, color=style.CHARCOAL, zorder=5, lw=0)
    hour_axis(c)
    peaks_all = scenario.max(axis=1)
    print(
        "scenario peaks (% of trust mean):",
        np.round(np.quantile(peaks_all, [0, 0.1, 0.5, 0.9, 0.98, 1]), 1),
    )
    # Show the middle 80% of the peaks in full; the highest tenth may run off the top.
    top = 10 * np.ceil(np.quantile(peaks_all, 0.9) / 10) + 10
    c.set_ylim(40, top)
    c.set_yticks([t for t in (50, 75, 100, 125, 150, 175) if t < top - 3])
    c.set_xlabel("Hour of the day", labelpad=1.5)
    c.set_ylabel("% of trust training mean", labelpad=1.5)
    lo, hi = np.quantile(peaks_all, [0.1, 0.9])
    d.plot(np.zeros_like(peaks_all), peaks_all, "_", ms=6, mew=0.4, color=style.BLUE, alpha=0.2)
    d.plot([0.55, 0.55], [lo, hi], color=style.BLUE, lw=2.0, solid_capstyle="butt")
    d.scatter(-0.3, centre.max(), s=20, color=style.BLUE, edgecolor="white", lw=0.5, zorder=5)
    d.scatter(0.25, total.max(), s=14, color=style.CHARCOAL, zorder=5, lw=0)
    d.set_xlim(-0.7, 1.0)
    d.set_xticks([])
    d.tick_params(axis="y", labelleft=False, length=0)
    for side in ("left", "bottom"):
        d.spines[side].set_visible(False)
    d.set_xlabel("All 512\npeaks", fontsize=5.6, color=style.ASH, labelpad=2)
    handles = [
        Line2D([], [], color=style.CHARCOAL, lw=0.95),
        Patch(color=style.LIGHT_BLUE),
        Line2D(
            [],
            [],
            color=style.LIGHT_BLUE,
            lw=1.0,
            marker="o",
            ms=2.3,
            markerfacecolor=style.BLUE,
            markeredgewidth=0,
        ),
        Line2D(
            [],
            [],
            color=style.BLUE,
            lw=1.3,
            marker="o",
            ms=3.6,
            markeredgecolor="white",
            markeredgewidth=0.4,
        ),
        Line2D([], [], color=style.BLUE, lw=2.0),
    ]
    fig.legend(
        handles,
        [
            "Meter readings",
            "Sites of one trust",
            "Possible days and peaks",
            "Median forecast",
            "Middle 80% of peaks",
        ],
        loc="lower center",
        bbox_to_anchor=(0.5, -0.012),
        ncol=5,
        fontsize=5.9,
        frameon=False,
        handlelength=1.4,
        columnspacing=1.0,
    )
    save(fig, "peaks_explain", "Site and trust peaks, and peaks of possible days")
    value("SitePeakHeight", f"{observed[p]:.1f}")
    value("SitePeakTime", clock)
    value("TrustSites", f"{len(js)}")
    value("TrustDay", pd.Timestamp(day).strftime("%-d %B %Y"))
    value("SumPeaksDay", f"{100 * (site_peak_sum / total.max() - 1):.0f}")
    value("SumPeaksMean", f"{excess.mean():.0f}")
    value("SumPeaksLo", f"{np.percentile(excess, 10):.0f}")
    value("SumPeaksHi", f"{np.percentile(excess, 90):.0f}")
    value("TrustDays", f"{len(joint)}")
    value("MedianPeakGap", f"{gap.mean():.1f}")
    value("MedianPeakBelowPct", f"{100 * np.mean(below):.0f}")
    value("ObservedAboveMedianPeakPct", f"{100 * np.mean(above):.0f}")
    value("DayMedianPeak", f"{centre.max():.0f}")
    value("DayPeakLo", f"{lo:.0f}")
    value("DayPeakHi", f"{hi:.0f}")
    value("DayObservedPeak", f"{total.max():.0f}")
    value("DayPeaksAboveChart", f"{100 * np.mean(peaks_all > top):.0f}")
    value("DayMedianScenarioPeak", f"{np.median(peaks_all):.0f}")


# ------------------------------------------------------------------------------------------
# Intervals and coverage
# ------------------------------------------------------------------------------------------


def coverage(s):
    rows = s.rows_of_site().head(7)
    days = rows.day.dt.strftime("%-d %b").tolist()
    fig = new_figure()
    heading(fig, 0.005, "Seven test days at the example site")
    heading(fig, 0.545, "Three widths, 11 June")
    heading(fig, 0.765, "Reliability diagram")
    a = fig.add_axes([0.06, 0.22, 0.445, 0.63])
    inside_total, count = 0, 0
    for k, (i, row) in enumerate(rows.iterrows()):
        t = int(row["first"]) + np.arange(48)
        y = s.h * s.arrays["y"][t, s.j]
        q = s.h * s.grid[i, :48]
        x = k * 50 + np.arange(48)
        a.fill_between(x, q[:, LO], q[:, HI], color=style.LIGHT_BLUE, alpha=0.6, lw=0)
        a.plot(x, q[:, MED], color=style.BLUE, lw=0.7)
        inside = (q[:, LO] <= y) & (y <= q[:, HI])
        a.scatter(x[inside], y[inside], s=2.2, color=style.CHARCOAL, lw=0, zorder=3)
        a.scatter(x[~inside], y[~inside], s=6, color=style.TEXT_ORANGE, lw=0, zorder=4)
        inside_total += inside.sum()
        count += len(y)
    a.set_xlim(-3, 7 * 50)
    a.set_xticks([k * 50 + 24 for k in range(7)])
    a.set_xticklabels(days)
    a.tick_params(axis="x", length=0, labelsize=5.8)
    a.set_ylim(30, 170)
    a.set_yticks([50, 100, 150])
    a.set_ylabel("% of site training mean", labelpad=1.5)
    a.grid(axis="y")
    share = 100 * inside_total / count
    handles = [
        Patch(color=style.LIGHT_BLUE, alpha=0.6),
        Line2D([], [], color=style.BLUE, lw=0.9),
        Line2D([], [], ls="", marker="o", ms=1.8, color=style.CHARCOAL),
        Line2D([], [], ls="", marker="o", ms=2.6, color=style.TEXT_ORANGE),
    ]
    a.legend(
        handles,
        ["80% interval", "Median", "Reading inside", "Reading outside"],
        loc="upper center",
        bbox_to_anchor=(0.5, -0.12),
        ncol=4,
        fontsize=5.8,
        handlelength=1.3,
        columnspacing=0.9,
    )
    fig.text(
        0.06,
        0.895,
        f"{inside_total} of {count} readings ({share:.1f}%) were inside the "
        "interval. The target is 80%.",
        fontsize=6.0,
        color=style.ASH,
        va="top",
    )

    # The example day with the issued interval made narrower or wider about the median.
    i = s.row.name
    q = s.h * s.grid[i, :48]
    y = s.target.meter.to_numpy()
    x = np.arange(48) / 2
    shares = {}
    for k, (factor, label) in enumerate(
        [(0.5, "Half as wide"), (1, "As issued"), (2, "Twice as wide")]
    ):
        bottom = 0.665 - 0.24 * k
        ax = fig.add_axes([0.548, bottom, 0.15, 0.105])
        lo = q[:, MED] - factor * (q[:, MED] - q[:, LO])
        hi = q[:, MED] + factor * (q[:, HI] - q[:, MED])
        inside = (lo <= y) & (y <= hi)
        shares[factor] = 100 * inside.mean()
        ax.fill_between(x, lo, hi, color=style.LIGHT_BLUE, alpha=0.6, lw=0)
        ax.scatter(x[inside], y[inside], s=1.6, color=style.CHARCOAL, lw=0, zorder=3)
        ax.scatter(x[~inside], y[~inside], s=4, color=style.TEXT_ORANGE, lw=0, zorder=4)
        ax.set_xlim(0, 24)
        ax.set_ylim(min(lo.min(), y.min()) - 5, max(hi.max(), y.max()) + 5)
        ax.set_xticks([])
        ax.set_yticks([])
        for side in ("left", "bottom"):
            ax.spines[side].set_visible(False)
        verdict = {0.5: "Too narrow", 1: "Close to the 80% target", 2: "Too wide"}[factor]
        fig.text(
            0.548, bottom + 0.212, f"{label}: {shares[factor]:.0f}% inside", fontsize=5.8, va="top"
        )
        fig.text(
            0.548,
            bottom + 0.165,
            verdict,
            fontsize=5.6,
            va="top",
            color=style.TEXT_ORANGE if factor != 1 else style.ASH,
        )

    quantiles = pd.read_csv(SCORES / "quantiles.csv")
    r = fig.add_axes([0.805, 0.22, 0.18, 0.63])
    r.plot([0, 100], [0, 100], color=style.ASH, lw=0.7, ls=(0, (3, 2)))
    examples = [
        ("climatology", 1, style.TEXT_ORANGE, "Too narrow"),
        ("large_c672", 14, style.BLUE, "Too wide"),
    ]
    for model, lead, color, label in examples:
        d = quantiles[(quantiles.model == model) & (quantiles.lead == lead)].sort_values("level")
        r.plot(100 * d.level, d.below_pct, color=color, lw=1.1, label=label)
    r.set(xlim=(0, 100), ylim=(0, 100), xticks=[0, 50, 100], yticks=[0, 50, 100])
    r.set_xlabel("Forecast percentile (%)", labelpad=1.5)
    r.set_ylabel("Readings below it (%)", labelpad=1.0)
    r.tick_params(labelsize=5.8)
    r.legend(loc="upper left", fontsize=5.6, handlelength=1.2, borderaxespad=0.2)
    r.text(97, 3, "Diagonal:\ncalibrated", fontsize=5.4, color=style.ASH, ha="right")
    save(fig, "coverage_explain", "80% intervals, coverage and reliability")
    value("CoverInside", f"{inside_total}")
    value("CoverCount", f"{count}")
    value("CoverShare", f"{share:.1f}")
    value("CoverFirstDay", rows.day.iloc[0].strftime("%-d %B %Y"))
    value("CoverLastDay", rows.day.iloc[-1].strftime("%-d %B %Y"))
    value("NarrowShare", f"{shares[0.5]:.0f}")
    value("IssuedShare", f"{shares[1]:.0f}")
    value("WideShare", f"{shares[2]:.0f}")
    scores = pd.read_csv(SCORES / "scores.csv").set_index(["model", "lead"])
    value("ClimateCover", f"{scores.loc[('climatology', 1), 'coverage80']:.1f}")
    value("ShortLargeCover", f"{scores.loc[('large_c672', 14), 'coverage80']:.1f}")


# ------------------------------------------------------------------------------------------
# Events and the Brier score
# ------------------------------------------------------------------------------------------


def event_probabilities(s, lead):
    """P(import above the site's training 90th percentile) for every scored reading."""
    rid, slots = np.where(s.panel.mask)
    threshold = s.threshold[s.test.j.to_numpy()[rid]]
    row, levels, forecast = s.native_large(lead)
    pos = pd.Index(row).get_indexer(rid)
    assert (pos >= 0).all()
    p = probability_above(forecast[pos, slots], threshold, levels)
    return p, (s.panel.y > threshold).astype(float)


def events(s):
    # The first test day with the example's weekday and any high reading at the example site.
    rows = s.rows_of_site()
    rows = rows.loc[rows.day.dt.dayofweek.eq(s.row.day.dayofweek)]
    high = [
        (s.arrays["y"][int(r["first"]) + np.arange(48), s.j] > s.threshold[s.j]).sum()
        for _, r in rows.iterrows()
    ]
    pick = rows.iloc[int(np.flatnonzero(np.array(high) > 0)[0])]
    t = int(pick["first"]) + np.arange(48)
    y = s.arrays["y"][t, s.j].astype(float)
    row, levels, forecast = s.native_large(1)
    q = forecast[int(np.flatnonzero(row == pick.name)[0]), :48].astype(float)
    threshold = s.threshold[s.j]
    p = probability_above(q, np.full(48, threshold), levels)
    o = y > threshold
    lv = list(np.round(levels, 6))
    median, upper = q[:, lv.index(0.5)], q[:, lv.index(0.9)]
    lower = q[:, lv.index(0.1)]

    p_all, o_all = event_probabilities(s, 1)
    base = o_all.mean()
    reference_bs = base * (1 - base)
    bs_large = np.mean((p_all - o_all) ** 2)
    scores = pd.read_csv(SCORES / "scores.csv").set_index(["model", "lead"])
    assert np.isclose(bs_large, scores.loc[("large_c32768", 1), "brier"], rtol=1e-6)
    ten = np.mean((0.1 - o_all) ** 2)

    hours = np.arange(48) / 2
    fig = new_figure()
    heading(fig, 0.005, f"One day with high readings at the example site, {pick.day:%-d %B}")
    a = fig.add_axes([0.075, 0.50, 0.43, 0.375])
    b = fig.add_axes([0.075, 0.13, 0.43, 0.26])
    a.fill_between(
        hours,
        s.h * lower,
        s.h * upper,
        color=style.LIGHT_BLUE,
        alpha=0.6,
        lw=0,
        label="80% interval",
    )
    a.plot(hours, s.h * median, color=style.BLUE, lw=1.1, label="Median")
    a.plot(hours, s.h * y, color=style.CHARCOAL, lw=0.9, label="Readings")
    a.axhline(s.h * threshold, color=style.TEXT_ORANGE, lw=0.9, ls=(0, (3, 1.6)))
    a.scatter(hours[o], s.h * y[o], s=9, color=style.TEXT_ORANGE, zorder=4, lw=0)
    a.text(
        23.7,
        s.h * threshold + 4,
        "High demand: above\nthe site's training\n90th percentile",
        fontsize=5.6,
        color=style.TEXT_ORANGE,
        ha="right",
        va="bottom",
    )
    hour_axis(a, labels=False)
    a.set_ylim(40, 190)
    a.set_yticks([50, 100, 150])
    a.set_ylabel("% of training mean", labelpad=1.5)
    a.legend(
        loc="upper center",
        bbox_to_anchor=(0.5, -0.02),
        ncol=3,
        fontsize=5.6,
        handlelength=1.2,
        borderaxespad=0.0,
        columnspacing=1.0,
    )
    b.bar(hours + 0.25, 100 * p, width=0.42, color=style.BLUE, lw=0)
    b.scatter(
        hours[o] + 0.25, np.full(o.sum(), 110), marker="v", s=7, color=style.TEXT_ORANGE, lw=0
    )
    b.text(
        hours[o][-1] + 1.0, 110, "High reading", fontsize=5.5, color=style.TEXT_ORANGE, va="center"
    )
    hour_axis(b)
    b.set_ylim(0, 118)
    b.set_yticks([0, 50, 100])
    b.set_ylabel("P(high) (%)", labelpad=1.5)
    b.set_xlabel("Hour of the day", labelpad=1.5)
    b.axhline(50, color=style.ASH, lw=0.5, ls=(0, (1.5, 1.5)))
    b.axhline(10, color=style.ASH, lw=0.5, ls=(0, (1.5, 1.5)))
    b.text(24.3, 50, "Median rule", fontsize=5.4, va="center", color=style.ASH)
    b.text(24.3, 10, "90th percentile\nrule", fontsize=5.4, va="center", color=style.ASH)

    heading(fig, 0.615, "Warnings from the median rule on this day")
    warn = median > threshold
    cells = {
        "Hits": int((warn & o).sum()),
        "False alarms": int((warn & ~o).sum()),
        "Misses": int((~warn & o).sum()),
        "Correct rejections": int((~warn & ~o).sum()),
    }
    assert sum(cells.values()) == 48
    ax = fig.add_axes([0.615, 0.425, 0.38, 0.47])
    ax.set(xlim=(0, 1), ylim=(0, 1))
    ax.axis("off")
    ax.text(0.385, 0.95, "High reading", ha="center", fontsize=6.0)
    ax.text(0.775, 0.95, "Other reading", ha="center", fontsize=6.0)
    for yy, label, names in [
        (0.63, "Warning", ["Hits", "False alarms"]),
        (0.21, "No warning", ["Misses", "Correct rejections"]),
    ]:
        ax.text(0.0, yy, label, va="center", fontsize=6.0)
        for xx, name in zip((0.215, 0.605), names, strict=True):
            ax.add_patch(Rectangle((xx, yy - 0.18), 0.34, 0.36, color=style.SHELL, lw=0))
            ax.text(
                xx + 0.17,
                yy + 0.05,
                f"{cells[name]}",
                ha="center",
                va="center",
                fontsize=7.6,
                color=style.OXFORD_BLUE,
            )
            ax.text(
                xx + 0.17, yy - 0.11, name, ha="center", va="center", fontsize=5.6, color=style.ASH
            )
    day_bs = np.mean((p - o) ** 2)
    day_ref = np.mean((base - o) ** 2)
    heading(fig, 0.615, "Brier score: mean of (probability − outcome)²", y=0.375)
    rows_text = [
        ("This day", f"{day_bs:.3f}", f"{day_ref:.3f}"),
        ("All 239,703 test readings", f"{bs_large:.3f}", f"{reference_bs:.3f}"),
        ("Brier skill score, all readings", f"{100 * (1 - bs_large / reference_bs):.0f}%", ""),
    ]
    fig.text(0.865, 0.29, "Chronos-3 Large", fontsize=5.7, color=style.ASH, ha="right", va="center")
    fig.text(
        0.985,
        0.29,
        f"Always {100 * base:.1f}%",
        fontsize=5.7,
        color=style.ASH,
        ha="right",
        va="center",
    )
    for k, (label, one, two) in enumerate(rows_text):
        yy = 0.22 - 0.07 * k
        fig.text(0.615, yy, label, fontsize=5.9, va="center")
        fig.text(0.865, yy, one, fontsize=6.2, va="center", ha="right")
        fig.text(0.985, yy, two, fontsize=6.2, va="center", ha="right")
    save(fig, "events_explain", "High-demand events, warnings and the Brier score")
    value("EventDay", pick.day.strftime("%-d %B %Y"))
    value("EventHigh", f"{int(o.sum())}")
    value("EventThreshold", f"{s.h * threshold:.0f}")
    value("EventHits", f"{cells['Hits']}")
    value("EventMisses", f"{cells['Misses']}")
    value("EventFalse", f"{cells['False alarms']}")
    value("EventQuiet", f"{cells['Correct rejections']}")
    value("EventDayBrier", f"{day_bs:.3f}")
    value("EventDayRef", f"{day_ref:.3f}")
    value("BaseRate", f"{100 * base:.1f}")
    value("Events", f"{int(o_all.sum()):,}")
    value("Readings", f"{len(o_all):,}")
    value("BrierRef", f"{reference_bs:.3f}")
    value("BrierTen", f"{ten:.3f}")
    value("BrierLargeOne", f"{bs_large:.3f}")
    return reference_bs


def brier(s, reference_bs):
    scores = pd.read_csv(SCORES / "scores.csv")
    scores["skill"] = 100 * (1 - scores.brier / reference_bs)
    table = scores.pivot(index="lead", columns="model", values="skill").loc[LEADS]
    lines = [
        ("large_c32768", "Chronos-3 Large", style.BLUE, "-", "o"),
        ("timestral_c32768", "Timestral", style.TEXT_GOLD, "-", "D"),
        ("chronos2_c8192", "Chronos-2", style.LIGHT_BLUE, "-", "^"),
        ("lgb_q_calendar", "Tree-based model", style.TEXT_TEAL, "-", "s"),
        ("lear", "LEAR model", style.PURPLE, "-", "D"),
        ("seasonal_ema", "Seasonal average", style.TEXT_ORANGE, "-", "v"),
        ("weekly_persistence", "Weekly persistence", style.ASH, "-", "o"),
        ("climatology", "Site climatology", style.MID_GREY, (0, (3, 1.6)), "x"),
    ]
    fig = new_figure()
    heading(fig, 0.005, "Brier skill against always issuing the base rate")
    heading(fig, 0.58, "Reliability diagram, Chronos-3 Large")
    a = fig.add_axes([0.075, 0.22, 0.36, 0.65])
    for key, label, color, ls, marker in lines:
        a.plot(LEADS, table[key], color=color, ls=ls, marker=marker, ms=2.6, lw=1.0, label=label)
    a.axhline(0, color=style.ASH, lw=0.6)
    a.set(xlim=(0.6, 14.4), xticks=LEADS, ylim=(-5, 62), yticks=[0, 20, 40, 60])
    a.set_xlabel("Days ahead", labelpad=1.5)
    a.set_ylabel("Brier skill score (%)", labelpad=1.5)
    a.grid(axis="y")
    a.legend(
        loc="upper left",
        bbox_to_anchor=(1.01, 1.02),
        fontsize=5.8,
        handlelength=1.6,
        labelspacing=0.6,
    )

    edges = np.array([0, 0.02, 0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0001])
    r = fig.add_axes([0.665, 0.22, 0.24, 0.65])
    r.plot([0, 100], [0, 100], color=style.ASH, lw=0.7, ls=(0, (3, 2)))
    rel = {}
    for lead, color, marker in [(1, style.BLUE, "o"), (14, style.LIGHT_BLUE, "s")]:
        p, o = event_probabilities(s, lead)
        brier_lead = scores.set_index(["model", "lead"]).loc[("large_c32768", lead), "brier"]
        assert np.isclose(np.mean((p - o) ** 2), brier_lead, rtol=1e-6)
        bins = np.digitize(p, edges) - 1
        frame = (
            pd.DataFrame({"bin": bins, "p": p, "o": o})
            .groupby("bin")
            .agg(p=("p", "mean"), o=("o", "mean"), n=("o", "size"))
        )
        rel[lead] = frame
        r.plot(
            100 * frame.p,
            100 * frame.o,
            color=color,
            marker=marker,
            ms=2.6,
            lw=1.0,
            label=f"{lead} day{'s' if lead > 1 else ''} ahead",
        )
    r.set(xlim=(0, 100), ylim=(0, 100), xticks=[0, 25, 50, 75, 100], yticks=[0, 25, 50, 75, 100])
    r.set_xlabel("Forecast probability (%)", labelpad=1.5)
    r.set_ylabel("High readings (%)", labelpad=1.5)
    r.grid(True)
    r.legend(loc="upper left", fontsize=5.7, handlelength=1.4)
    # Sharpness: how often each probability was issued (one day ahead).
    one = rel[1]
    inset = fig.add_axes([0.93, 0.22, 0.055, 0.65], sharey=r)
    shares = 100 * one.n / one.n.sum()
    inset.barh(100 * one.p, shares, height=3.2, color=style.BLUE, lw=0)
    inset.set_xlim(0, 60)
    inset.set_xticks([0, 50])
    inset.tick_params(axis="y", labelleft=False, length=0)
    inset.tick_params(axis="x", labelsize=5.4, pad=1)
    inset.spines["left"].set_visible(False)
    inset.set_xlabel("Share (%)", fontsize=5.4, labelpad=1.5)
    low = one.loc[one.p < 0.05, "n"].sum() / one.n.sum()
    save(fig, "brier", "Brier skill by lead and reliability of event probabilities")

    sk = table
    value("BssLargeOne", f"{sk.loc[1, 'large_c32768']:.0f}")
    value("BssLargeFourteen", f"{sk.loc[14, 'large_c32768']:.0f}")
    value("BssTimestralOne", f"{sk.loc[1, 'timestral_c32768']:.0f}")
    value("BssTreeOne", f"{sk.loc[1, 'lgb_q_calendar']:.0f}")
    value("BssTreeFourteen", f"{sk.loc[14, 'lgb_q_calendar']:.0f}")
    value("BssLearOne", f"{sk.loc[1, 'lear']:.0f}")
    value("BssLearFourteen", f"{sk.loc[14, 'lear']:.0f}")
    value("BssPersistOne", f"{sk.loc[1, 'weekly_persistence']:.0f}")
    value("BssClimateOne", f"{sk.loc[1, 'climatology']:.0f}")
    value("BssLastOne", f"{sk.loc[1, 'last_reading']:.0f}".replace("-", "$-$"))
    value("LowProbabilityShare", f"{100 * low:.0f}")
    return rel


def paired_brier(s, reference_bs):
    """Paired 14-day block intervals for Large minus the calendar tree and weekly persistence."""
    rid, _ = np.where(s.panel.mask)
    threshold = s.threshold[s.test.j.to_numpy()[rid]]
    rows = []
    for lead in (1, 14):
        p_large, o = event_probabilities(s, lead)
        _, grids = next(benchmark_grids(s.out, s.keys, s.arrays, s.test, [lead]))
        loss = {"large_c32768": (p_large - o) ** 2}
        for key in ("lgb_q_calendar", "weekly_persistence"):
            p = probability_above(grids[key][s.panel.mask], threshold, np.asarray(LEVELS))
            loss[key] = (p - o) ** 2
        cells = {k: s.panel.collect(v) for k, v in loss.items()}
        for key in ("lgb_q_calendar", "weekly_persistence"):
            diff = s.panel.compare({"brier": cells["large_c32768"]}, {"brier": cells[key]})[0]
            rows.append(dict(lead=lead, reference=key, **diff))
    out = pd.DataFrame(rows)
    for col in ("change", "lo", "hi"):
        out[col + "_skill_pp"] = -100 * out[col] / reference_bs
    out.to_csv(HERE / "figures/brier_paired.csv", index=False)
    print(out.to_string())
    for _, r in out.iterrows():
        name = {"lgb_q_calendar": "Tree", "weekly_persistence": "Persist"}[r.reference]
        lead = {1: "One", 14: "Fourteen"}[r.lead]
        # Skill gain of Large over the reference, in percentage points of the base-rate loss.
        value(f"BssGain{name}{lead}", f"{r.change_skill_pp:.1f}")
        value(f"BssGain{name}{lead}Lo", f"{r.hi_skill_pp:.1f}")
        value(f"BssGain{name}{lead}Hi", f"{r.lo_skill_pp:.1f}")


def main():
    s = Study()
    rules(s)
    models(s)
    lear_explain(s)
    errors(s)
    peaks(s)
    coverage(s)
    reference_bs = events(s)
    brier(s, reference_bs)
    paired_brier(s, reference_bs)
    text = "".join(f"\\newcommand{{\\{k}}}{{{v}}}\n" for k, v in sorted(VALUES.items()))
    (HERE / "benchmark_explain_values.tex").write_text(
        "% Written by figures_explain_benchmark.py. Do not edit by hand.\n" + text
    )
    print(text)


if __name__ == "__main__":
    main()
