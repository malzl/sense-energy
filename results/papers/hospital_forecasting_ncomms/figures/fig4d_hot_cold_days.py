"""Figure 4d: cold and hot days side by side: demand against its usual level, and how far the
median forecasts fell short, one day ahead.

Main test (239,703 readings, 77 sites, 69 dates). A site-day's class is the daily mean of the
ECMWF control forecast issued for it: 5 C or less (360 site-days on 15 dates), 5 to 18 C (4,021
on 65) and 18 C or more (651 on 15).

Plotted, each as the median over sites of a site's ratio of sums on the class readings:
- demand over its usual level, in % of the usual level. Usual: the median of the same wall-clock
  half-hour on the same weekday one, two and three weeks before and after, on days that are not
  bank holidays and have an ERA5 daily mean between 5 and 18 C;
- reading minus median forecast, in % of the import on the same readings (above zero the forecast
  was too low), for LightGBM with meter and calendar, LightGBM with the temperature forecast as
  well, and Chronos-3 Large (meter history only).
95% intervals: 3,999 draws of the test's 25 14-day date blocks; a site without class readings in
a draw drops out of it. Cold days fall in 9 blocks and hot days in 8, most readings in one or two
of them, so these intervals are rough.

The briefing (slides 43 and 44) gave the forecast shortfalls as the mean over sites and the demand
as the median site; here all four use the median site so that they can share an axis. The data
file holds both. The paired change from the temperature input (mean over sites) is in the data
file as well. This script reads the archived forecasts; it fits nothing (about 15 s).

Time stamps: the usual level is matched on the wall clock of the meter (never converted). The
briefing matched on converted time; the difference is at most 0.4 points in an interval limit.
"""

import sys
import warnings

import _fig4 as F
import _paper as P
import numpy as np
import pandas as pd

sys.path.insert(0, str(P.ROOT / "results/papers/hospital_forecasting/revision"))

DRAWS, SEED = 3999, 413
CLASSES = {  # tick label -> rule on the forecast daily mean; cold to hot
    "5 °C or less": lambda t: t <= 5,
    "5 to 18 °C": lambda t: (t > 5) & (t < 18),
    "18 °C or more": lambda t: t >= 18,
}
# quantity -> (legend entry: the reference that demand is set against, colour, marker, offset on
# the class axis)
SERIES = {
    "usual": ("usual level", F.OBSERVED, "o", -0.27),
    "lgb_q_calendar": (f"{F.TREE_NAME} forecast", F.TREE, F.TREE_MARKER, -0.09),
    "lgb_q_weather": (
        f"{F.TREE_NAME} forecast with temperature",
        F.TREE,
        F.TEMPERATURE_MARKER,
        0.09,
    ),
    "large": (f"{F.LARGE[0]} forecast", F.FOUNDATION, F.LARGE[2], 0.27),
}


def readings():
    """The scored readings one day ahead: import, class temperature, usual level, medians."""
    from design import positions
    from engineered_calibration import train_history
    from engineered_scores import SitePanel
    from horizon_design import path_for
    from weather_analysis import weather_days

    from sense_energy.config import DATA_DIR

    out, a, test, candidates, keep, _ = train_history("main")
    panel = SitePanel(test, a)
    rid, slots = np.where(panel.mask)
    assert (len(rid), panel.ns, panel.dates) == (239703, 77, 69)
    target, _ = positions(test)
    at = target[rid, slots]
    j = test.j.to_numpy()[rid]
    _, (current, _) = weather_days(candidates[keep].reset_index(drop=True), test, a, 1)
    c = dict(y=panel.y, rid=rid, day=test.day.to_numpy()[rid], temp=current[rid, 0])
    for name in ("lgb_q_calendar", "lgb_q_weather"):
        c[name] = np.load(path_for(out, name, 1), mmap_mode="r")[panel.mask][:, 6]  # median
    with np.load(out / "chronos3/native/d01/large_c32768.npz") as f:
        row = pd.Index(f["row"]).get_indexer(rid)
        assert (row >= 0).all()
        c["large"] = f["forecast"][row, slots][:, list(np.round(f["levels"], 6)).index(0.5)]

    # Usual level on the wall clock: the stamps are a regular half-hour grid of local time.
    stamps = P.wall_clock(a["utc"])
    assert (np.diff(stamps.asi8) == 30 * 60 * 10**9).all()
    days = pd.DatetimeIndex(stamps.normalize().unique())
    of_day = days.get_indexer(stamps.normalize())
    sites = pd.read_csv(out / "roster.csv").site.to_numpy()  # for the join only, never written
    era = pd.read_parquet(
        DATA_DIR / "interim/weather_daily.parquet", columns=["date", "site_code", "t_mean"]
    )
    era = era[era.site_code.isin(sites)].pivot(index="date", columns="site_code", values="t_mean")
    era.index = pd.DatetimeIndex(era.index)
    mild = era.reindex(index=days, columns=sites).to_numpy()
    mild = (mild > 5) & (mild < 18)
    holiday = days.isin(P.bank_holidays())
    weeks = []
    for w in (-3, -2, -1, 1, 2, 3):
        other = at + 336 * w
        inside = (other >= 0) & (other < len(stamps))
        other = np.clip(other, 0, len(stamps) - 1)
        d = of_day[other]
        weeks.append(np.where(inside & ~holiday[d] & mild[d, j], a["y"][other, j], np.nan))
    weeks = np.stack(weeks)
    some = np.isfinite(weeks).any(axis=0)
    c["usual"] = np.full(len(at), np.nan)
    c["usual"][some] = np.nanmedian(weeks[:, some], axis=0)
    return panel, c


def summarise(panel, c):
    weights = np.random.default_rng(SEED).multinomial(
        panel.nb, np.full(panel.nb, 1 / panel.nb), size=DRAWS
    )
    block = panel.cell // panel.ns

    def ratio(pick, num, den, how):
        """Site ratio of sums, the median or mean over sites, and its block interval."""
        n = panel.collect(np.where(pick, num, 0))
        d = panel.collect(np.where(pick, den, 0))
        active = d.sum(0) > 0
        centre, nan_centre = (np.median, np.nanmedian) if how == "median" else (np.mean, np.nanmean)
        with np.errstate(invalid="ignore", divide="ignore"), warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)  # a draw without any class reading
            boots = nan_centre((weights @ n) / (weights @ d), axis=1)
        lo, hi = np.quantile(boots[np.isfinite(boots)], [0.025, 0.975])
        return 100 * centre(n.sum(0)[active] / d.sum(0)[active]), 100 * lo, 100 * hi

    y, known = c["y"], np.isfinite(c["usual"])
    usual = np.where(known, c["usual"], 0)
    rows = []
    for label, rule in CLASSES.items():
        pick = rule(c["temp"])
        support = dict(
            temperature_class=label.replace("°C", "C"),
            site_days=int(np.unique(c["rid"][pick]).size),
            dates=int(np.unique(c["day"][pick]).size),
            date_blocks=int(np.unique(block[pick]).size),
            readings=int(pick.sum()),
        )
        for name in SERIES:
            if name == "usual":
                num, den, sel, unit = (
                    np.where(known, y - usual, 0),
                    usual,
                    pick & known,
                    "usual level",
                )
            else:
                num, den, sel, unit = y - c[name], y, pick, "import on the same readings"
            row = dict(support, quantity=name, percent_of=unit)
            for how in ("median", "mean"):
                value, lo, hi = ratio(sel, num, den, how)
                row.update({f"{how}_site_pct": value, f"{how}_lo": lo, f"{how}_hi": hi})
            rows.append(row)
        value, lo, hi = ratio(pick, c["lgb_q_calendar"] - c["lgb_q_weather"], y, "mean")
        rows.append(
            dict(
                support,
                quantity="lgb_q_weather minus lgb_q_calendar (paired)",
                percent_of="import on the same readings",
                mean_site_pct=value,
                mean_lo=lo,
                mean_hi=hi,
            )
        )
    return pd.DataFrame(rows)


def main():
    data = summarise(*readings())
    fig, ax = P.st.figure(P.st.SINGLE_COLUMN)
    P.st.reference_line(ax, 0)
    for name, (label, color, marker, shift) in SERIES.items():
        part = data[data.quantity == name]
        for x, r in enumerate(part.itertuples(index=False)):
            F.interval(ax, x + shift, r.median_site_pct, r.median_lo, r.median_hi, color, marker)
        ax.plot([], [], label=label, **F.marker_style(color, marker))
    ax.set_xticks(range(len(CLASSES)), list(CLASSES))
    ax.set(
        xlim=(-0.5, len(CLASSES) - 0.5),
        ylim=(-8, 10),
        yticks=range(-8, 11, 2),
        xlabel="Forecast daily mean temperature",
        ylabel="Demand above reference (%)",
    )
    P.st.style_axis(ax, grid="y")
    ax.tick_params(axis="x", length=0)
    P.st.add_bottom_legend(ax, lowercase=False, ncol=2, anchor_y=-0.21, bottom=0.34)
    fig.subplots_adjust(left=0.14, right=0.985, top=0.985)
    F.full_width(fig)
    names = {
        "usual": "demand over its usual level",
        "lgb_q_calendar": "LightGBM, meter and calendar",
        "lgb_q_weather": "LightGBM with temperature forecast",
        "large": "Chronos-3 Large",
        "lgb_q_weather minus lgb_q_calendar (paired)": "change from the temperature input (paired, shortfall with minus without)",
    }
    data["quantity"] = data.quantity.map(names)
    P.save(fig, "fig4d_hot_cold_days", data=data.round(3))


if __name__ == "__main__":
    main()
