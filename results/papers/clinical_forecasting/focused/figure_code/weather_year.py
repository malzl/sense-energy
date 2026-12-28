"""Weather figure, panel c: the day-ahead temperature forecasts of the test period at the 77 sites.

Three strips on one date axis (1 June 2025 to 8 May 2026, the 340 test dates plus the two dates on
which the clocks changed):
* top: day-ahead daily mean 2-m temperature forecast issued for each site (the paper's input: the
  ECMWF ensemble control run of the issue day, interpolated to each half-hour of the target day
  and averaged; ``inputs/temperature_test_d01.npz`` of the v2 experiment, as in
  ``weather/temperature.py``): median across sites (black line) and 10th to 90th percentile across
  sites (grey band);
* middle: share of sites on a cold day (forecast below the site's 10th percentile) or a hot day
  (above its 90th percentile), thresholds from 1 June 2023 to 31 May 2025 (727 days, clock-change
  days excluded): the classification of ``weather/temperature.py``; TEMPERATURE colours;
* bottom: ensemble spread a day ahead: standard deviation across the control and the ten perturbed
  members of the day-ahead daily mean (00-18 UTC of the target day, 00 UTC run of the day
  before; TIGGE site extracts), averaged over sites.
Dashed lines: the target days of the maps (panels a and b).
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from matplotlib.dates import DateFormatter, MonthLocator
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import _nature as N  # noqa: E402
import _weather as W  # noqa: E402

NAME = "weather_year"
DATA = N.ROOT / "results/experiments/hospital_forecast_v2"
TEST_START = pd.Timestamp("2025-06-01")
HEIGHT = 67.6
STRIPS = [
    ("temperature", 22.0),
    ("share", 12.0),
    ("spread", 12.0),
]  # axes heights (mm), top to bottom
GAP = 2.2  # mm between strips
SHARE_LABEL = "Sites (%)"
SPREAD_LABEL = "Spread (K)"
TEMP_LABEL = "Temperature\nforecast (°C)"


def issued():
    """Days, issued day-ahead daily means (days x sites), reference and test masks."""
    a = dict(np.load(DATA / "panel.npz"))
    r = pd.read_csv(DATA / "roster.csv").sort_values("j")
    days = pd.DatetimeIndex(a["day"][::48])
    clock = a["clock_change"][::48].astype(bool)
    ref = (days >= "2023-06-01") & (days < TEST_START) & ~clock
    test = (days >= TEST_START) & ~clock
    assert (ref.sum(), test.sum()) == (727, 340)
    with np.load(DATA / "inputs/temperature_test_d01.npz") as f:
        path = f["past"].reshape(-1, 48, len(r))
    t = path.mean(1, dtype=float)
    assert t.shape == (len(days), 77) and np.isfinite(t).all()
    return days, t, ref, test, clock


def main():
    days, t, ref, test, clock = issued()
    lower, upper = np.quantile(t[ref], [0.1, 0.9], axis=0)
    cold = (t < lower) & test[:, None]
    hot = (t > upper) & test[:, None]
    shown = (days >= TEST_START) & (days <= pd.Timestamp(W.TEST[1]))
    assert shown.sum() == 342 and (shown & ~test).sum() == 2
    x = days[shown]
    tt = t[shown]
    median = np.median(tt, axis=1)
    p10, p90 = np.percentile(tt, [10, 90], axis=1)
    cold_share = 100 * cold[shown].mean(1)
    hot_share = 100 * hot[shown].mean(1)
    # Same classification as the paper: on the scored site-days (test cases with at least one
    # observation) it gives the published 1,920 cold and 3,738 hot site-days.
    a = dict(np.load(DATA / "panel.npz"))
    c = pd.read_parquet(DATA / "cases/d01.parquet")
    c = c[c.split.eq("test") & c.eligible].reset_index(drop=True)
    d, j = c["first"].to_numpy() // 48, c.j.to_numpy()
    y = a["y"].reshape(-1, 48, 77).transpose(0, 2, 1)
    n = np.isfinite(y[d, j]).sum(1) * test[d]
    scored = n > 0
    assert (cold[d, j][scored].sum(), hot[d, j][scored].sum()) == (1920, 3738)

    ens = W.site_daily(roster=W.roster_codes())
    spread = ens.groupby(["day", "site"]).t.std(ddof=1).groupby("day").mean()
    spread = spread.reindex(x)
    assert spread.notna().all()

    fig, ax0 = N.panel("full", HEIGHT, legend_rows=1, left=N.MARGIN["left"] + 3.0)
    m = fig._nature_margins
    w, h = fig._nature_size
    ax0.remove()
    axes, top = {}, h - m["top"]
    for key, hh in STRIPS:
        bottom = top - hh
        axes[key] = fig.add_axes(
            [m["left"] / w, bottom / h, 1 - (m["left"] + m["right"]) / w, hh / h]
        )
        top = bottom - GAP
    assert abs(top + GAP - m["bottom"]) < 1.5, (top + GAP, m["bottom"])

    ax = axes["temperature"]
    ax.fill_between(x, p10, p90, color=N.NEUTRAL, alpha=0.8, lw=0, zorder=1)
    ax.plot(x, median, color=N.OBSERVED, lw=N.LW["secondary"], zorder=3)
    ax.set_ylabel(TEMP_LABEL)
    ax.set_ylim(-6, 28)
    ax.set_yticks([0, 10, 20])
    ax = axes["share"]
    ax.bar(x, hot_share, width=1.0, color=N.TEMPERATURE["hot"], lw=0)
    ax.bar(x, cold_share, width=1.0, color=N.TEMPERATURE["cold"], lw=0)
    ax.set_ylim(0, 100)
    ax.set_yticks([0, 100])
    ax.set_ylabel(SHARE_LABEL)
    ax = axes["spread"]
    ax.fill_between(x, 0, spread.to_numpy(), color=N.SECONDARY, lw=0, step="mid")
    ax.set_ylim(0, 1.2)
    ax.set_yticks([0, 1])
    ax.set_ylabel(SPREAD_LABEL)

    for key, ax in axes.items():
        N.style_axis(ax, grid="y" if key == "temperature" else None)
        ax.set_xlim(x[0] - pd.Timedelta(hours=12), x[-1] + pd.Timedelta(hours=12))
        for _, target in W.EXAMPLES.values():
            ax.axvline(pd.Timestamp(target), **N.REFERENCE_LINE)
        ax.xaxis.set_major_locator(MonthLocator())
        if key != "spread":
            ax.tick_params(axis="x", labelbottom=False)
        ax.yaxis.set_label_coords(-0.045, 0.5)
    axes["spread"].xaxis.set_major_formatter(DateFormatter("%b"))
    axes["spread"].set_xlabel(N.LABELS["date"] + " (June 2025 to May 2026)")

    handles = [
        Line2D([], [], color=N.OBSERVED, lw=N.LW["secondary"]),
        Patch(facecolor=N.NEUTRAL, alpha=0.8, lw=0),
        Patch(facecolor=N.TEMPERATURE["cold"], lw=0),
        Patch(facecolor=N.TEMPERATURE["hot"], lw=0),
        Patch(facecolor=N.SECONDARY, lw=0),
    ]
    N.legend_below(
        fig,
        handles,
        [
            "median across sites",
            "10th to 90th percentile",
            "cold day",
            "hot day",
            "ensemble spread",
        ],
    )

    data = pd.DataFrame(
        {
            "day": x.date,
            "median_c": median,
            "p10_c": p10,
            "p90_c": p90,
            "cold_share_pct": cold_share,
            "hot_share_pct": hot_share,
            "spread_k": spread.to_numpy(),
        }
    )
    N.save(fig, NAME, data)
    print(
        f"spread median {spread.median():.2f} K, max {spread.max():.2f} K; "
        f"site-median range {median.min():.1f} to {median.max():.1f} C"
    )
    print(
        f"days with >=50% of sites cold: {(cold_share >= 50).sum()}, hot: {(hot_share >= 50).sum()}"
    )


if __name__ == "__main__":
    main()
