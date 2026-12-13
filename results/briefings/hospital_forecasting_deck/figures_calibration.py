"""Calibration of the Chronos-3 Large foundation model: diagnosis, recalibration and results.

calibration_diagnosis  share of readings below each of the 103 forecast percentiles minus the
                       percentile, one and 14 days ahead; readings outside the 50, 80, 90 and 98%
                       intervals per 100 against the target; 80% coverage of each of the 77 sites
calibration_method     the example site on its last complete test day, one day ahead: the issued
                       and the relabelled 80% intervals; the relabelling map fitted for that day
calibration_results    80% coverage by lead before and after recalibration; change of scaled CRPS
                       with paired 95% intervals; readings outside the intervals after relabelling

Reads the frozen tables of code/scripts/hospital_forecast/calibration_recal.py
(results/experiments/hospital_forecast/main/calibration/) and the native Chronos-3 Large archive.
Each recalibration uses only scheduled test dates whose readings had ended before the forecast
issue; dates with fewer than four such dates keep the issued forecast. All numbers for the slide
text go to calibration_values.tex (macro prefix \\Cx).
"""

import os

for _name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_name, "2")

import sys  # noqa: E402
from pathlib import Path  # noqa: E402

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(ROOT / "code/scripts/deck"))
sys.path.insert(0, str(ROOT / "code/scripts/hospital_forecast"))
import _deck as style  # noqa: E402
import figures_explain_benchmark as fx  # noqa: E402
from design import positions  # noqa: E402

CAL = fx.STUDY / "calibration"
LEADS = fx.LEADS
MINUS = fx.MINUS
VALUES = {}
WIDTHS = (0.5, 0.8, 0.9, 0.98)
SEASONS = {
    12: "winter",
    1: "winter",
    2: "winter",
    3: "spring",
    4: "spring",
    5: "spring",
    6: "summer",
    7: "summer",
    8: "summer",
    9: "autumn",
    10: "autumn",
    11: "autumn",
}
ISSUED, RELABEL, SCALE = style.BLUE, style.TEXT_ORANGE, style.TEXT_TEAL
FAR = style.LIGHT_BLUE  # the issued forecast 14 days ahead
METHODS = {  # name in the tables: (legend label, colour, marker)
    "spread": ("One width factor", SCALE, "o"),
    "spread_site": ("Width factor for each site", style.PURPLE, "v"),
    "spread_hour": ("Width factor for each 3-hour band", style.TEXT_GOLD, "^"),
    "levels": ("Relabelled percentiles", RELABEL, "s"),
}


def value(name, text):
    assert name.isalpha(), name
    VALUES["Cx" + name] = text


def num(x, digits=1):
    """Number for the slide text, with a typeset minus (and no minus before a zero)."""
    text = f"{x:.{digits}f}"
    if float(text) == 0:
        text = f"{0:.{digits}f}"
    return text.replace("-", "$-$")


def normal_cost():
    """CRPS of a normal forecast whose 80% interval holds 85% of readings, against the true
    normal: E|X - Y| - E|X - X'| / 2 with X ~ N(0, s^2), Y ~ N(0, 1)."""
    from scipy.stats import norm

    s = norm.ppf(0.925) / norm.ppf(0.9)
    crps = np.sqrt(2 / np.pi) * (np.sqrt(1 + s**2) - s / np.sqrt(2))
    best = np.sqrt(2 / np.pi) * (np.sqrt(2) - 1 / np.sqrt(2))
    return 100 * (s - 1), 100 * (crps / best - 1)


def outside(curve, lead, model):
    """Readings outside the central intervals of WIDTHS, per 100 and in % of the target."""
    d = curve[(curve.lead == lead) & (curve.model == model)].set_index("nominal")
    per100 = np.array(
        [100 * (1 - d.observed.loc[d.index[np.argmin(np.abs(d.index - w))]]) for w in WIDTHS]
    )
    return per100, per100 / np.array([100 * (1 - w) for w in WIDTHS]) * 100


def ratio_panel(ax, bars):
    """Bars of readings outside each interval in % of the target; the target is 100."""
    x = np.arange(len(WIDTHS))
    ax.axhline(100, color=style.ASH, lw=0.7, ls=(0, (3, 2)), zorder=3)
    for k, (label, v, color) in enumerate(bars):
        ax.bar(x + (k - 0.5) * 0.36, v, width=0.34, color=color, label=label, lw=0)
    ax.set_xticks(x)
    ax.set_xticklabels([f"{100 * w:.0f}%" for w in WIDTHS])
    ax.set_xlabel("Interval", labelpad=1.5)
    ax.set_ylabel("Readings outside, % of target", labelpad=1.0)
    ax.set_ylim(0, 110)
    ax.set_yticks([0, 25, 50, 75, 100])
    ax.grid(axis="y")


def ordinal(n):
    return f"{n}{'st' if n % 10 == 1 and n % 100 != 11 else 'th'}"


def lead_axis(ax):
    ax.set_xticks(range(len(LEADS)))
    ax.set_xticklabels([str(k) for k in LEADS])
    ax.set_xlim(-0.5, len(LEADS) - 0.5)
    ax.set_xlabel("Days ahead", labelpad=1.5)


# ------------------------------------------------------------------------------------------
# Data
# ------------------------------------------------------------------------------------------


class Readings:
    """Scored readings of the common test panel with the native Large percentiles."""

    def __init__(self, s):
        self.s = s
        self.rid, self.slots = np.where(s.panel.mask)
        self.y = s.panel.y
        t, _ = positions(s.test)
        self.clock = s.arrays["slot"][t[self.rid, self.slots]].astype(int)
        day = pd.DatetimeIndex(s.test.day.to_numpy()[self.rid])
        self.day = day
        self.dates = pd.DatetimeIndex(sorted(day.unique()))
        self.season = np.array([SEASONS[m] for m in day.month])
        self.q = {}
        for lead in (1, 14):
            row, self.levels, forecast = s.native_large(lead)
            pos = pd.Index(row).get_indexer(self.rid)
            assert (pos >= 0).all()
            self.q[lead] = forecast[pos, self.slots].astype(float)

    def inside80(self, lead):
        lv = self.levels
        lo, hi = np.argmin(np.abs(lv - 0.1)), np.argmin(np.abs(lv - 0.9))
        q = self.q[lead]
        return (q[:, lo] <= self.y) & (self.y <= q[:, hi])

    def level_map(self, lead, target):
        """Relabelling fitted for one target date: the issued level used for each level."""
        issue = target - pd.Timedelta(days=lead)
        cal = self.dates[self.dates <= issue - pd.Timedelta(days=1)]
        keep = self.day.isin(cal)
        share = (self.y[keep, None] <= self.q[lead][keep]).mean(axis=0)
        share = np.maximum.accumulate(share)
        tau = np.r_[0.0, self.levels, 1.0]
        observed = np.r_[0.0, share, 1.0] + np.arange(len(tau)) * 1e-9
        observed[-1] = max(observed[-1], 1.0)
        return np.interp(self.levels, observed, tau), len(cal)

    def relabel(self, q, p):
        """Quantiles at the issued levels p, linear between knots, constant outside."""
        lv = self.levels
        pc = np.clip(p, lv[0], lv[-1])
        j = np.clip(np.searchsorted(lv, pc, side="right") - 1, 0, len(lv) - 2)
        w = (pc - lv[j]) / (lv[j + 1] - lv[j])
        return q[..., j] + w * (q[..., j + 1] - q[..., j])


# ------------------------------------------------------------------------------------------
# Diagnosis
# ------------------------------------------------------------------------------------------


def diagnosis(r):
    rel = pd.read_csv(CAL / "reliability.csv")
    curve = pd.read_csv(CAL / "coverage_curve.csv")
    sites = pd.read_csv(CAL / "site_coverage.csv")
    fig = fx.new_figure()
    fx.heading(fig, 0.005, "Distance from the reliability diagonal")
    fx.heading(fig, 0.39, "Readings outside each interval")
    fx.heading(fig, 0.70, "80% interval: readings inside, by site")

    a = fig.add_axes([0.07, 0.25, 0.275, 0.61])
    a.axhline(0, color=style.ASH, lw=0.7, ls=(0, (3, 2)))
    for lead, color in ((1, ISSUED), (14, FAR)):
        d = rel[(rel.lead == lead) & (rel.model == "raw")].sort_values("level")
        a.plot(
            100 * d.level,
            100 * (d.observed - d.level),
            color=color,
            lw=1.2,
            label=f"{lead} day{'s' if lead > 1 else ''} ahead",
        )
    ticks = (-4, -2, 0, 2, 4)
    a.set(xlim=(0, 100), xticks=[0, 25, 50, 75, 100], ylim=(-5, 5), yticks=ticks)
    a.set_yticklabels([f"{v:+d}".replace("-", MINUS) if v else "0" for v in ticks])
    a.set_xlabel("Forecast percentile (%)", labelpad=1.5)
    a.set_ylabel("Difference (percentage points)", labelpad=2.0)
    a.grid(axis="y")
    a.text(30, -4.4, "Lower tail too wide", fontsize=5.6, color=style.ASH)
    a.text(98, 4.3, "Upper tail too wide", fontsize=5.6, color=style.ASH, ha="right")
    a.legend(
        loc="upper center",
        bbox_to_anchor=(0.5, -0.22),
        ncol=2,
        fontsize=5.8,
        handlelength=1.3,
        columnspacing=1.0,
    )

    b = fig.add_axes([0.445, 0.25, 0.22, 0.61])
    ratio_panel(
        b,
        [
            ("1 day ahead", outside(curve, 1, "raw")[1], ISSUED),
            ("14 days ahead", outside(curve, 14, "raw")[1], FAR),
        ],
    )
    handles = [
        Patch(color=ISSUED, lw=0),
        Patch(color=FAR, lw=0),
        Line2D([], [], color=style.ASH, lw=0.7, ls=(0, (3, 2))),
    ]
    b.legend(
        handles,
        ["1 day ahead", "14 days ahead", "Target"],
        loc="upper center",
        bbox_to_anchor=(0.5, -0.22),
        ncol=3,
        fontsize=5.8,
        handlelength=0.9,
        columnspacing=0.8,
    )

    c = fig.add_axes([0.755, 0.25, 0.235, 0.61])
    c.axhline(80, color=style.ASH, lw=0.7, ls=(0, (3, 2)))
    rng = np.random.default_rng(0)
    raw = sites[sites.model == "raw"]
    for k, lead in enumerate(LEADS):
        v = raw.loc[raw.lead == lead, "coverage80"].to_numpy()
        c.scatter(k + rng.uniform(-0.22, 0.22, len(v)), v, s=2.6, color=ISSUED, alpha=0.55, lw=0)
        c.plot([k - 0.3, k + 0.3], [np.median(v)] * 2, color=style.CHARCOAL, lw=1.0)
    lead_axis(c)
    c.set_ylim(70, 96)
    c.set_yticks([70, 80, 90])
    c.set_ylabel("Readings inside (%)", labelpad=1.0)
    c.grid(axis="y")
    handles = [
        Line2D([], [], ls="", marker="o", ms=2.0, color=ISSUED, alpha=0.7),
        Line2D([], [], color=style.CHARCOAL, lw=1.0),
        Line2D([], [], color=style.ASH, lw=0.7, ls=(0, (3, 2))),
    ]
    c.legend(
        handles,
        ["Site", "Median site", "Target"],
        loc="upper center",
        bbox_to_anchor=(0.5, -0.22),
        ncol=3,
        fontsize=5.8,
        handlelength=1.2,
        columnspacing=0.9,
    )
    fx.save(fig, "calibration_diagnosis", "Calibration of Chronos-3 Large as issued")

    # Numbers for the slide.
    for lead, tag in ((1, "One"), (14, "Fourteen")):
        d = curve[(curve.lead == lead) & (curve.model == "raw")].set_index("nominal")
        for w in WIDTHS:
            key = d.index[np.argmin(np.abs(d.index - w))]
            value(
                f"Raw{tag}Cover{['Fifty', 'Eighty', 'Ninety', 'NinetyEight'][WIDTHS.index(w)]}",
                f"{100 * d.observed.loc[key]:.1f}",
            )
        v = raw.loc[raw.lead == lead, "coverage80"]
        value(f"SitesAbove{tag}", f"{int((v > 80).sum())}")
        value(f"SiteMedian{tag}", f"{v.median():.1f}")
        inside = r.inside80(lead)
        band = pd.Series(inside).groupby(r.clock // 6).mean().mul(100)
        season = pd.Series(inside).groupby(r.season).mean().mul(100)
        value(f"BandMin{tag}", f"{band.min():.1f}")
        value(f"BandMax{tag}", f"{band.max():.1f}")
        value(f"SeasonMin{tag}", f"{season.min():.1f}")
        value(f"SeasonMax{tag}", f"{season.max():.1f}")
        lv = r.levels
        lo, hi = np.argmin(np.abs(lv - 0.1)), np.argmin(np.abs(lv - 0.9))
        md = np.argmin(np.abs(lv - 0.5))
        value(f"BelowMedian{tag}", f"{100 * (r.y < r.q[lead][:, md]).mean():.1f}")
        per100, ratio = outside(curve, lead, "raw")
        value(f"OutsideRatioNinetyEight{tag}", f"{ratio[-1]:.1f}")
        value(f"OutsidePerThousandNinetyEight{tag}", f"{10 * per100[-1]:.1f}")
        below = 100 * (r.y < r.q[lead][:, lo]).mean()
        above = 100 * (r.y > r.q[lead][:, hi]).mean()
        value(f"Below{tag}", f"{below:.1f}")
        value(f"Above{tag}", f"{above:.1f}")
    value("Sites", f"{raw.site.nunique()}")
    print(VALUES)


# ------------------------------------------------------------------------------------------
# Method
# ------------------------------------------------------------------------------------------


def method(r):
    s = r.s
    params = pd.read_csv(CAL / "parameters.csv", parse_dates=["date"])
    example = np.load(CAL / "example.npz")
    rows = s.rows_of_site()
    i = rows.index[-1]
    target = rows.day.iloc[-1]
    row_ids, levels, forecast = s.native_large(1)
    q = forecast[pd.Index(row_ids).get_indexer([i])[0], :48].astype(float) * s.h
    t = int(s.test.loc[i, "first"]) + np.arange(48)
    y = s.h * s.arrays["y"][t, s.j]
    p, n_cal = r.level_map(1, target)
    # Check against the map that calibration_recal.py stored for the last date.
    p_last, _ = r.level_map(1, r.dates[-1])
    assert np.allclose(p_last, example["last_map"], atol=1e-6)
    qn = r.relabel(q, p)
    lo, hi = np.argmin(np.abs(levels - 0.1)), np.argmin(np.abs(levels - 0.9))
    md = np.argmin(np.abs(levels - 0.5))

    style.setup()
    fig = plt.figure(figsize=(88.0 * style.MM, fx.HEIGHT * style.MM))
    fx.heading(fig, 0.01, f"Example site, {target:%-d %B %Y}, one day ahead")
    fx.heading(fig, 0.705, "Fitted for this day")
    a = fig.add_axes([0.095, 0.29, 0.555, 0.57])
    x = np.arange(48) / 2
    a.fill_between(
        x, q[:, lo], q[:, hi], color=style.LIGHT_BLUE, alpha=0.6, lw=0, label="Issued 80% interval"
    )
    a.plot(x, qn[:, lo], color=RELABEL, lw=0.9, label="Relabelled 80% interval")
    a.plot(x, qn[:, hi], color=RELABEL, lw=0.9)
    a.plot(x, q[:, md], color=ISSUED, lw=0.7, label="Median")
    a.scatter(x, y, s=2.4, color=style.CHARCOAL, lw=0, zorder=4, label="Reading")
    fx.hour_axis(a)
    a.set_xlabel("Hour of day", labelpad=1.5)
    a.set_ylabel("% of site training mean", labelpad=1.0)
    a.legend(
        loc="upper center",
        bbox_to_anchor=(0.5, -0.22),
        ncol=2,
        fontsize=5.6,
        handlelength=1.2,
        columnspacing=0.8,
        labelspacing=0.3,
    )
    width_issued = np.mean(q[:, hi] - q[:, lo])
    width_new = np.mean(qn[:, hi] - qn[:, lo])

    one = params[params.lead == 1].set_index("date")
    scale = one.scale.loc[target]
    x0, x1, y0, step = 0.705, 0.985, 0.865, 0.066
    fx.note(fig, x0, y0, f"From {n_cal} earlier test days")
    fig.text(x0, y0 - 1.3 * step, "One width factor", fontsize=6.2, va="top")
    fig.text(
        x1, y0 - 1.3 * step, f"\u00d7{scale:.2f}", fontsize=6.2, va="top", ha="right", color=SCALE
    )
    fig.text(x0, y0 - 2.6 * step, "Relabelled percentiles", fontsize=6.2, va="top")
    fx.note(fig, x0, y0 - 3.6 * step, "New")
    fx.note(fig, x1, y0 - 3.6 * step, "Issued", ha="right")
    keys = {}
    for k, level in enumerate((0.01, 0.1, 0.5, 0.9, 0.99)):
        j = int(np.argmin(np.abs(levels - level)))
        keys[level] = j
        y_ = y0 - (4.6 + k) * step
        fig.text(x0, y_, ordinal(round(100 * level)), fontsize=6.2, va="top")
        fig.text(x1, y_, f"{100 * p[j]:.1f}th", fontsize=6.2, va="top", ha="right", color=RELABEL)
    k10, k90 = keys[0.1], keys[0.9]
    fx.save(fig, "calibration_method", "Two recalibration methods on the example day")

    value("ExampleDay", f"{target:%-d %B %Y}")
    value("ExampleDates", f"{n_cal}")
    value("ExampleScale", f"{scale:.2f}")
    value("ExampleFirst", f"{100 * p[keys[0.01]]:.1f}")
    value("ExampleMedian", f"{100 * p[keys[0.5]]:.1f}")
    value("ExampleLast", f"{100 * p[keys[0.99]]:.1f}")
    value("ExampleTenth", f"{100 * p[k10]:.1f}")
    value("ExampleNinetieth", f"{100 * p[k90]:.1f}")
    value("ExampleWidthCut", f"{100 * (1 - width_new / width_issued):.0f}")
    value("ScaleMin", f"{params.scale.min():.2f}")
    value("ScaleMax", f"{params.scale.max():.2f}")
    value("ScaleMedianOne", f"{one.scale.median():.2f}")
    value("ScaleMedianFourteen", f"{params[params.lead == 14].scale.median():.2f}")
    first = params.groupby("lead").date.min()
    value("FirstReadyOne", f"{first.loc[1]:%-d %B}")
    value("FirstReadyFourteen", f"{first.loc[14]:%-d %B}")


# ------------------------------------------------------------------------------------------
# Results
# ------------------------------------------------------------------------------------------


def results():
    scores = pd.read_csv(CAL / "scores.csv")
    paired = pd.read_csv(CAL / "paired.csv")
    curve = pd.read_csv(CAL / "coverage_curve.csv")
    sc = scores[scores.subset == "all"].set_index(["lead", "model"])
    pa = paired[paired.subset == "all"].set_index(["lead", "model", "metric"])
    fig = fx.new_figure()
    fx.heading(fig, 0.005, "Readings inside the 80% interval")
    fx.heading(fig, 0.36, "Scaled CRPS, recalibrated minus issued")
    fx.heading(fig, 0.725, "Readings outside, one day ahead")
    bottom, height = 0.30, 0.56
    xs = np.arange(len(LEADS))
    marks = {
        "raw": ("As issued", ISSUED, "o"),
        **METHODS,
        "cqr80": ("Conformal 80% interval", style.MID_GREY, "D"),
    }

    a = fig.add_axes([0.05, bottom, 0.245, height])
    a.axhline(80, color=style.ASH, lw=0.7, ls=(0, (3, 2)))
    for model in ("raw", "spread", "cqr80", "levels"):
        label, color, marker = marks[model]
        v = [sc.loc[(k, model), "coverage80"] for k in LEADS]
        a.plot(xs, v, color=color, lw=1.0, marker=marker, ms=2.6, label=label)
    lead_axis(a)
    a.set_ylim(78, 88)
    a.set_yticks([78, 80, 82, 84, 86, 88])
    a.set_ylabel("Readings inside (%)", labelpad=1.0)
    a.grid(axis="y")

    b = fig.add_axes([0.405, bottom, 0.25, height])
    b.axhline(0, color=style.ASH, lw=0.7, ls=(0, (3, 2)))
    for k, (model, (label, color, marker)) in enumerate(METHODS.items()):
        dx = (k - 1.5) * 0.16
        d = [pa.loc[(lead, model, "site_ncrps")] for lead in LEADS]
        v = np.array([e.change for e in d])
        err = np.array([[e.change - e.lo for e in d], [e.hi - e.change for e in d]])
        b.errorbar(
            xs + dx,
            v,
            yerr=err,
            fmt=marker,
            ms=2.6,
            color=color,
            elinewidth=0.8,
            capsize=0,
            label=label,
        )
    lead_axis(b)
    ticks = (-0.12, -0.08, -0.04, 0, 0.04)
    b.set_ylim(-0.13, 0.06)
    b.set_yticks(ticks)
    b.set_yticklabels([f"{v:+.2f}".replace("-", MINUS) if v else "0" for v in ticks])
    b.set_ylabel("Change (points)", labelpad=1.0)
    b.grid(axis="y")

    c = fig.add_axes([0.765, bottom, 0.225, height])
    per_raw, ratio_raw = outside(curve, 1, "raw")
    per_new, ratio_new = outside(curve, 1, "levels")
    ratio_panel(
        c, [("As issued", ratio_raw, ISSUED), ("Relabelled percentiles", ratio_new, RELABEL)]
    )
    handles = [
        Line2D([], [], color=marks[m][1], marker=marks[m][2], ms=2.6, lw=1.0)
        for m in ("raw", "spread", "spread_site", "spread_hour", "levels", "cqr80")
    ]
    handles.append(Line2D([], [], color=style.ASH, lw=0.7, ls=(0, (3, 2))))
    labels = [
        marks[m][0] for m in ("raw", "spread", "spread_site", "spread_hour", "levels", "cqr80")
    ] + ["Target"]
    fig.legend(
        handles,
        labels,
        loc="lower center",
        bbox_to_anchor=(0.5, 0.0),
        ncol=4,
        fontsize=5.8,
        handlelength=1.6,
        columnspacing=1.2,
        labelspacing=0.35,
    )
    outside_values = {"raw": (per_raw, ratio_raw), "levels": (per_new, ratio_new)}
    fx.save(fig, "calibration_results", "Coverage and CRPS after recalibration")

    words = {1: "One", 2: "Two", 3: "Three", 7: "Seven", 14: "Fourteen"}
    names = {
        "spread": "Scale",
        "spread_site": "Site",
        "spread_hour": "Band",
        "levels": "Relabel",
        "cqr80": "Conformal",
    }
    for lead in LEADS:
        tag = words[lead]
        value(f"RawScore{tag}", f"{sc.loc[(lead, 'raw'), 'site_ncrps']:.2f}")
        value(f"RawCover{tag}", f"{sc.loc[(lead, 'raw'), 'coverage80']:.1f}")
        for model, name in names.items():
            value(f"{name}Cover{tag}", f"{sc.loc[(lead, model), 'coverage80']:.1f}")
            if model == "cqr80":
                continue
            e = pa.loc[(lead, model, "site_ncrps")]
            value(f"{name}Change{tag}", num(e.change, 3))
            value(f"{name}Lo{tag}", num(e.lo, 3))
            value(f"{name}Hi{tag}", num(e.hi, 3))
            raw = sc.loc[(lead, "raw"), "site_ncrps"]
            value(f"{name}Pct{tag}", num(100 * e.change / raw, 1))
            value(f"{name}Score{tag}", f"{sc.loc[(lead, model), 'site_ncrps']:.2f}")
            i = pa.loc[(lead, model, "interval_score80_kwh")]
            value(f"{name}IsChange{tag}", num(i.change, 2))
            value(f"{name}IsLo{tag}", num(i.lo, 2))
            value(f"{name}IsHi{tag}", num(i.hi, 2))
        b13 = pa.loc[(lead, "blend13", "site_ncrps")]
        value(f"BlendChange{tag}", num(b13.change, 3))
        value(f"BlendLo{tag}", num(b13.lo, 3))
        value(f"BlendHi{tag}", num(b13.hi, 3))
    pct = [
        100 * pa.loc[(lead, "levels", "site_ncrps")].change / sc.loc[(lead, "raw"), "site_ncrps"]
        for lead in LEADS
    ]
    value("RelabelCutMin", f"{-max(pct):.1f}")
    value("RelabelCutMax", f"{-min(pct):.1f}")
    wider, cost = normal_cost()
    value("NormalWider", f"{wider:.0f}")
    value("NormalCost", f"{cost:.1f}")
    order = ["Fifty", "Eighty", "Ninety", "NinetyEight"]
    for model, (per, ratio) in outside_values.items():
        tag = names.get(model, "Raw")
        for w, o, q in zip(order, per, ratio, strict=True):
            value(f"Outside{tag}{w}", f"{o:.1f}")
            value(f"OutsideRatio{tag}{w}", f"{q:.0f}")
    cal = scores[scores.subset == "calibrated"].set_index(["lead", "model"])
    pc = paired[paired.subset == "calibrated"].set_index(["lead", "model", "metric"])
    for lead in (1, 14):
        e = pc.loc[(lead, "levels", "site_ncrps")]
        tag = words[lead]
        value(f"CalDates{tag}", f"{int(cal.loc[(lead, 'raw'), 'dates'])}")
        value(f"CalRelabelChange{tag}", num(e.change, 3))
        value(f"CalRelabelLo{tag}", num(e.lo, 3))
        value(f"CalRelabelHi{tag}", num(e.hi, 3))


def write_values():
    lines = [f"\\newcommand{{\\{k}}}{{{v}}}" for k, v in sorted(VALUES.items())]
    (HERE / "calibration_values.tex").write_text("\n".join(lines) + "\n")
    print("wrote calibration_values.tex,", len(lines), "macros")


def main():
    s = fx.Study()
    r = Readings(s)
    diagnosis(r)
    method(r)
    results()
    write_values()


if __name__ == "__main__":
    main()
