"""Weather extremes: demand and forecast errors on hot and cold forecast days.

Main test panel (77 sites, 69 scheduled dates), one and two days ahead: the temperature archive
covers all readings only at these two leads (part of the readings at three days). A site-day's
class comes from its issued daily mean temperature, as on the weather_days slide: hot is 18 C or
more, cold is 5 C or less. The tails, 20 C or more and 4 C or less, hold about the hottest and the
coldest 5% of site-days.

Demand reaction: each reading against the median of the same local half-hour on the same weekday
one, two and three weeks before and after. Reference days have an ERA5 daily mean between 5 and
18 C and are not bank holidays. We give the median site, because the measure is biased upwards
at CHP sites (event audit of 2026-11-16).

Forecast error: reading minus the median forecast, in % of the site's import on the same
readings, sites with equal weight (as the deck's bias). Paired 95% intervals resample 14-day date
blocks of the class readings (SitePanel). Chronos-3 Large has no weather input; the tree is
LightGBM with the calendar, without and with the issued temperature.

Writes figures/weather_warm.pdf, figures/weather_cold.pdf and weather_extremes_values.tex.
"""

import os

for _name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_name, "4")

import re  # noqa: E402
import sys  # noqa: E402
from pathlib import Path  # noqa: E402

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT / "code/scripts/deck"))
sys.path.insert(0, str(ROOT / "code/scripts/hospital_forecast"))
sys.path.insert(0, str(ROOT / "results/papers/hospital_forecasting/revision"))
import _deck as style  # noqa: E402
from design import TZ, _holiday_set  # noqa: E402
from engineered_calibration import train_history  # noqa: E402
from engineered_scores import SitePanel  # noqa: E402
from horizon_design import path_for  # noqa: E402
from spatial import LEVELS  # noqa: E402
from uncertainty import crps  # noqa: E402
from weather_analysis import weather_days  # noqa: E402

from sense_energy.config import DATA_DIR  # noqa: E402

WIDTH, HEIGHT = 145.6, 53.0
LEADS = (1, 2)
MODELS = {
    "large": ("Chronos-3 Large", style.TEXT_ORANGE, "o"),
    "lgb_q_calendar": ("Tree-based model", style.TEXT_TEAL, "s"),
    "lgb_q_weather": ("Tree-based model with temperature", style.BLUE, "D"),
}
ORDINARY = "ordinary"
CLASSES = {
    "warm": {"hot": lambda t: t >= 18, "tail": lambda t: t >= 20},
    "cold": {"hot": lambda t: t <= 5, "tail": lambda t: t <= 4},
}
LABELS = {
    "warm": ("18 °C or more", "20 °C or more"),
    "cold": ("5 °C or less", "4 °C or less"),
}
LIMITS = {"warm": (-6, 12), "cold": (-4, 14)}
VALUES = {}


def value(name, text):
    assert name.isalpha(), name
    if re.fullmatch(r"-\d[\d.,]*", text):
        text = "$-$" + text[1:]  # a typeset minus, as in the other value files
    VALUES["Wx" + name] = text


def signed(x, digits=1):
    return f"{x:+.{digits}f}".replace("-", "$-$")


# ------------------------------------------------------------------------------------------
# Readings
# ------------------------------------------------------------------------------------------


def readings():
    """One row for each scored reading: site, day, clock slot, temperatures and forecasts."""
    out, a, test, candidates, keep, _ = train_history("main")
    hist = candidates[keep].reset_index(drop=True)
    panel = SitePanel(test, a)
    rid, slots = np.where(panel.mask)
    if (len(rid), panel.ns, panel.dates) != (239703, 77, 69):
        raise ValueError("Unexpected test panel")
    from design import positions

    target, _ = positions(test)
    tabs = target[rid, slots]
    c = dict(
        rid=rid,
        slots=slots,
        tabs=tabs,
        y=panel.y,
        j=test.j.to_numpy()[rid],
        clock=a["slot"][tabs].astype(int),
        day=test.day.to_numpy()[rid],
    )
    for lead in LEADS:
        _, (current, _) = weather_days(hist, test, a, lead)
        c[f"temp{lead}"] = current[rid, 0]
        for name in ("lgb_q_calendar", "lgb_q_weather"):
            grid = np.load(path_for(out, name, lead), mmap_mode="r")[panel.mask]
            c[f"{name}_med{lead}"] = grid[:, list(np.round(LEVELS, 6)).index(0.5)]
            c[f"{name}_crps{lead}"] = crps(panel.y, grid, LEVELS)
        with np.load(out / f"chronos3/native/d{lead:02d}/large_c32768.npz") as f:
            pos = pd.Index(f["row"]).get_indexer(rid)
            assert (pos >= 0).all()
            grid, levels = f["forecast"][pos, slots], f["levels"]
        c[f"large_med{lead}"] = grid[:, list(np.round(levels, 6)).index(0.5)]
        c[f"large_crps{lead}"] = crps(panel.y, grid, levels)
    c["ref"] = usual_level(out, a, c)
    return test, a, panel, c


def usual_level(out, a, c):
    """Median of the same local half-hour on the same weekday 1 to 3 weeks either side, on
    days with an ERA5 daily mean between 5 and 18 C that are not bank holidays."""
    names = pd.read_csv(out / "roster.csv").site.to_numpy()
    local = pd.to_datetime(a["utc"], unit="ns", utc=True).tz_convert(TZ).tz_localize(None)
    epoch = pd.Timestamp("2000-01-01")
    day = (local.normalize() - epoch).days.to_numpy()
    day = day - day.min()
    offset = (local.normalize() - epoch).days.min()
    where = np.full((day.max() + 1, 48), -1)
    where[day, a["slot"].astype(int)] = np.arange(len(day))
    era = pd.read_parquet(
        DATA_DIR / "interim/weather_daily.parquet", columns=["date", "site_code", "t_mean"]
    )
    era = era[era.site_code.isin(names)].pivot(index="date", columns="site_code", values="t_mean")
    era = era.reindex(columns=names)
    rows = (pd.DatetimeIndex(era.index) - epoch).days.to_numpy() - offset
    mean = np.full((day.max() + 1, len(names)), np.nan)
    inside = (rows >= 0) & (rows <= day.max())
    mean[rows[inside]] = era.to_numpy()[inside]
    holidays = {(pd.Timestamp(h) - epoch).days - offset for h in _holiday_set(range(2022, 2028))}
    d, j, clock = day[c["tabs"]], c["j"], c["clock"]
    refs = []
    for weeks in (-3, -2, -1, 1, 2, 3):
        other = np.clip(d + 7 * weeks, 0, day.max())
        idx = where[other, clock]
        t = mean[other, j]
        bad = (idx < 0) | np.isin(other, list(holidays)) | ~((t > 5) & (t < 18))
        refs.append(np.where(bad, np.nan, a["y"][np.maximum(idx, 0), j]))
    stack = np.stack(refs)
    usual = np.full(len(d), np.nan)
    some = np.isfinite(stack).any(axis=0)
    usual[some] = np.nanmedian(stack[:, some], axis=0)
    return usual


# ------------------------------------------------------------------------------------------
# Statistics
# ------------------------------------------------------------------------------------------


#: The resampling of the weather_days stage (ensemble_calibration.py): 3,999 draws of the
#: full panel's 14-day date blocks; a site without class readings in a draw drops out of it.
DRAWS, SEED = 3999, 413


class Group:
    """The readings of one temperature class on the full panel's 14-day date blocks."""

    def __init__(self, panel, c, sel, draws):
        self.panel, self.sel, self.draws = panel, sel, draws
        self.dates = int(np.unique(c["day"][sel]).size)
        self.blocks = int(np.unique(panel.cell[sel] // panel.ns).size)
        self.site_days = int(np.unique(c["rid"][sel]).size)

    def cells(self, v):
        return self.panel.collect(np.where(self.sel, v, 0))

    def ratio(self, num, den, how):
        """Site ratio of sums, then the mean or the median over sites; 95% block interval."""
        n, d = self.cells(num), self.cells(den)
        active = d.sum(0) > 0
        site = n.sum(0)[active] / d.sum(0)[active]
        centre, nancentre = (np.median, np.nanmedian) if how == "median" else (np.mean, np.nanmean)
        with np.errstate(invalid="ignore", divide="ignore"):
            boots = nancentre((self.draws @ n) / (self.draws @ d), axis=1)
        boots = boots[np.isfinite(boots)]  # a draw without any class reading has no value
        return 100 * centre(site), *(100 * np.quantile(boots, [0.025, 0.975]))

    def paired(self, a, b, y):
        """Site-equal change, a minus b, relative to the import of the class readings."""
        return self.ratio(a - b, y, "mean")


def hourly(c, sel, num, den, how="median"):
    """Ratio of sums for each site and hour of day, then the median (or mean) over sites."""
    hour = c["clock"] // 2
    out = []
    for h in range(24):
        s = sel & (hour == h)
        n = np.bincount(c["j"][s], num[s], minlength=77)
        d = np.bincount(c["j"][s], den[s], minlength=77)
        active = d > 0
        site = n[active] / d[active]
        out.append(100 * (np.median(site) if how == "median" else np.mean(site)))
    return np.array(out)


def summarise(panel, c):
    y, usual = c["y"], c["ref"]
    draws = np.random.default_rng(SEED).multinomial(
        panel.nb, np.full(panel.nb, 1 / panel.nb), size=DRAWS
    )
    known = np.isfinite(usual)
    gap = np.where(known, y - usual, 0)
    result = {}
    for side, classes in CLASSES.items():
        r = result[side] = {}
        t1 = c["temp1"]
        masks = {
            ORDINARY: (t1 > 5) & (t1 < 18),
            "hot": classes["hot"](t1),
            "tail": classes["tail"](t1),
        }
        for key, m in masks.items():
            g = Group(panel, c, m & known, draws)
            r[f"reaction_{key}"] = g.ratio(gap, np.where(known, usual, 0), "median")
            r[f"dates_{key}"] = g.dates
            r[f"blocks_{key}"] = g.blocks
            r[f"sitedays_{key}"] = g.site_days
            r[f"hours_{key}"] = hourly(c, m & known, gap, np.where(known, usual, 0))
        for lead in LEADS:
            tl = c[f"temp{lead}"]
            lead_masks = {
                ORDINARY: (tl > 5) & (tl < 18),
                "hot": classes["hot"](tl),
                "tail": classes["tail"](tl),
            }
            for key, m in lead_masks.items():
                g = Group(panel, c, m, draws)
                r[f"dates_{key}_{lead}"] = g.dates
                r[f"blocks_{key}_{lead}"] = g.blocks
                r[f"sitedays_{key}_{lead}"] = g.site_days
                for model in MODELS:
                    err = y - c[f"{model}_med{lead}"]
                    r[f"bias_{model}_{key}_{lead}"] = g.ratio(err, y, "mean")
                    r[f"crps_{model}_{key}_{lead}"] = g.ratio(c[f"{model}_crps{lead}"], y, "mean")
                    if lead == 1:
                        r[f"hours_{model}_{key}"] = hourly(c, m, err, y)
                # Temperature input: tree with minus tree without, on the same readings.
                r[f"fix_bias_{key}_{lead}"] = g.paired(
                    y - c[f"lgb_q_weather_med{lead}"], y - c[f"lgb_q_calendar_med{lead}"], y
                )
                r[f"fix_crps_{key}_{lead}"] = g.paired(
                    c[f"lgb_q_weather_crps{lead}"], c[f"lgb_q_calendar_crps{lead}"], y
                )
                r[f"large_vs_weather_crps_{key}_{lead}"] = g.paired(
                    c[f"large_crps{lead}"], c[f"lgb_q_weather_crps{lead}"], y
                )
                r[f"large_vs_weather_bias_{key}_{lead}"] = g.paired(
                    y - c[f"large_med{lead}"], y - c[f"lgb_q_weather_med{lead}"], y
                )
    return result


# ------------------------------------------------------------------------------------------
# Figures
# ------------------------------------------------------------------------------------------


def heading(fig, x, text):
    fig.text(x, 0.973, text, va="top", weight="bold")


def hour_axis(ax):
    ax.set_xlim(0, 24)
    ax.set_xticks([0, 6, 12, 18, 24], ["00", "06", "12", "18", "24"])
    ax.set_xlabel("Hour of the day", labelpad=1.5)


def draw(side, r):
    style.setup()
    fig = plt.figure(figsize=(WIDTH * style.MM, HEIGHT * style.MM))
    hours = np.arange(24) + 0.5
    hot_label, tail_label = LABELS[side]
    word = "hot" if side == "warm" else "cold"

    # Demand against the usual level, median site.
    heading(fig, 0.008, f"Import on {word} days against usual days")
    ax = fig.add_axes([0.065, 0.3, 0.255, 0.56])
    ax.axhline(0, color=style.ASH, lw=0.6)
    shades = (style.STONE, style.MID_GREY, style.CHARCOAL)
    for key, shade in zip((ORDINARY, "hot", "tail"), shades, strict=True):
        ax.plot(hours, r[f"hours_{key}"], color=shade, lw=1.2)
    hour_axis(ax)
    ax.set_ylabel("Above usual (%)", labelpad=1.5)
    ax.grid(axis="y")
    ax.legend(
        [Line2D([], [], color=col, lw=1.2) for col in shades],
        ["5 to 18\u2009°C", hot_label, tail_label],
        loc="upper center",
        bbox_to_anchor=(0.5, -0.25),
        ncol=3,
        fontsize=5.8,
        frameon=False,
        handlelength=1.2,
        columnspacing=0.9,
    )

    # Error of the median forecast by hour on the hot (cold) days, one day ahead.
    heading(fig, 0.385, f"Forecast error at {hot_label}, one day ahead")
    bx = fig.add_axes([0.43, 0.3, 0.255, 0.56])
    bx.axhline(0, color=style.ASH, lw=0.6)
    for model, (_, colour, _) in MODELS.items():
        bx.plot(hours, r[f"hours_{model}_hot"], color=colour, lw=1.1)
    hour_axis(bx)
    bx.set_ylabel("Reading minus forecast (%)", labelpad=1.5)
    bx.grid(axis="y")

    # Mean error by class one day ahead, sites with equal weight, 95% intervals.
    heading(fig, 0.76, "Mean error by class")
    cx = fig.add_axes([0.80, 0.3, 0.185, 0.56])
    rows = [(ORDINARY, "5 to 18\u2009°C"), ("hot", hot_label), ("tail", tail_label)]
    for i, (key, _) in enumerate(rows):
        for k, (model, (_, colour, marker)) in enumerate(MODELS.items()):
            est, lo, hi = r[f"bias_{model}_{key}_1"]
            yv = len(rows) - 1 - i + (1 - k) * 0.24
            left, right = LIMITS[side]
            cx.plot([max(lo, left), min(hi, right)], [yv, yv], color=colour, lw=0.8)
            for edge, bound, tip in ((left, lo, "<"), (right, hi, ">")):
                if (bound < edge) if tip == "<" else (bound > edge):
                    cx.plot(edge, yv, marker=tip, ms=2.4, color=colour, lw=0, clip_on=False)
            cx.plot(est, yv, marker=marker, ms=2.8, color=colour, lw=0)
    cx.set_yticks(range(len(rows))[::-1], [label for _, label in rows], fontsize=5.8)
    cx.set_ylim(-0.5, len(rows) - 0.5)
    cx.tick_params(axis="y", length=0)
    cx.axvline(0, color=style.ASH, lw=0.6)
    cx.set_xlim(*LIMITS[side])
    cx.set_xlabel("Reading minus forecast (%)", labelpad=1.5)
    cx.grid(axis="x")
    cx.spines["left"].set_visible(False)

    fig.legend(
        [Line2D([], [], color=col, marker=mk, ms=2.8, lw=1.0) for _, col, mk in MODELS.values()],
        [name for name, _, _ in MODELS.values()],
        loc="lower right",
        bbox_to_anchor=(0.995, 0.0),
        ncol=3,
        fontsize=5.8,
        frameon=False,
        handlelength=1.4,
        columnspacing=1.0,
    )
    fig.savefig(
        HERE / f"figures/weather_{side}.pdf",
        metadata={"Title": f"Demand and forecast errors on {word} days", "CreationDate": None},
    )
    plt.close(fig)


# ------------------------------------------------------------------------------------------
# Slide values
# ------------------------------------------------------------------------------------------


def values(r):
    for side, tag in (("warm", "Hot"), ("cold", "Cold")):
        s = r[side]
        for key, name in ((ORDINARY, "Usual"), ("hot", ""), ("tail", "Tail")):
            est, lo, hi = s[f"reaction_{key}"]
            value(f"{tag}{name}Rise", f"{est:.1f}")
            value(f"{tag}{name}RiseRound", f"{est:.0f}")
            value(f"{tag}{name}RiseLo", f"{lo:.1f}")
            value(f"{tag}{name}RiseHi", f"{hi:.1f}")
            value(f"{tag}{name}Dates", f"{s[f'dates_{key}']}")
            value(f"{tag}{name}SiteDays", f"{s[f'sitedays_{key}']:,}")
        for lead, word in ((1, "One"), (2, "Two")):
            for key, name in (("hot", ""), ("tail", "Tail"), (ORDINARY, "Usual")):
                for model, short in (
                    ("large", "Large"),
                    ("lgb_q_calendar", "Tree"),
                    ("lgb_q_weather", "Wtree"),
                ):
                    est, lo, hi = s[f"bias_{model}_{key}_{lead}"]
                    value(f"{tag}{name}Bias{short}{word}", f"{est:.1f}")
                    value(f"{tag}{name}Bias{short}{word}Lo", f"{lo:.1f}")
                    value(f"{tag}{name}Bias{short}{word}Hi", f"{hi:.1f}")
                    value(
                        f"{tag}{name}Crps{short}{word}", f"{s[f'crps_{model}_{key}_{lead}'][0]:.1f}"
                    )
                for kind, label in (
                    ("fix_bias", "FixBias"),
                    ("fix_crps", "FixCrps"),
                    ("large_vs_weather_crps", "LargeVsWtreeCrps"),
                    ("large_vs_weather_bias", "LargeVsWtreeBias"),
                ):
                    est, lo, hi = s[f"{kind}_{key}_{lead}"]
                    digits = 2 if "Crps" in label else 1
                    value(f"{tag}{name}{label}{word}", signed(est, digits))
                    value(f"{tag}{name}{label}{word}Lo", signed(lo, digits))
                    value(f"{tag}{name}{label}{word}Hi", signed(hi, digits))
                value(f"{tag}{name}Dates{word}", f"{s[f'dates_{key}_{lead}']}")
    text = "".join(f"\\newcommand{{\\{k}}}{{{v}}}\n" for k, v in sorted(VALUES.items()))
    (HERE / "weather_extremes_values.tex").write_text(
        "% Written by figures_weather_extremes.py from the main test panel.\n" + text
    )


def check_weather_days(panel, c):
    """The paired CRPS change on the classes of weather_days.csv must reproduce that table."""
    days = pd.read_csv(ROOT / "results/experiments/weather_calibration/weather_days.csv")
    draws = np.random.default_rng(SEED).multinomial(
        panel.nb, np.full(panel.nb, 1 / panel.nb), size=DRAWS
    )
    for lead in LEADS:
        t = c[f"temp{lead}"]
        for label, m in (("Daily mean 18 C or more", t >= 18), ("Daily mean 5 C or less", t <= 5)):
            row = days[days.lead.eq(lead) & days.group.eq(label)].iloc[0]
            got = Group(panel, c, m, draws).paired(
                c[f"lgb_q_weather_crps{lead}"], c[f"lgb_q_calendar_crps{lead}"], c["y"]
            )
            np.testing.assert_allclose(
                got,
                row[["change_pp", "change_lo", "change_hi"]].to_numpy(dtype=float),
                rtol=1e-6,
                atol=1e-9,
            )


def main():
    test, a, panel, c = readings()
    check_weather_days(panel, c)
    r = summarise(panel, c)
    for side in r:
        draw(side, r[side])
    values(r)
    for side, s in r.items():
        print(side)
        for key, v in s.items():
            if not key.startswith("hours"):
                print(f"  {key}: {np.round(v, 2) if not isinstance(v, int) else v}")
            else:
                print(f"  {key}: {np.round(v, 1)}")


if __name__ == "__main__":
    main()
