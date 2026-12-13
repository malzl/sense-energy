"""Fig. 3a (float fig2_float): one week of observed imports and one-day-ahead forecasts from
Chronos-3 Large (median and central 50% and 80% intervals) at the example inpatient site.

Frozen data: ``figures/fig2a_fan_data.csv`` (written by ``analysis/fig3a_fan.py``; the site and
week were chosen there by rule: the inpatient site whose CRPS is closest to the inpatient median,
first complete Monday-to-Sunday week from 1 October 2025). Each day is a separate forecast, so
bands and medians are drawn day by day and do not join across midnight; the observed series is
continuous. Full width, axes aligned on the left with b and d.
"""

import _benchmark as B
import numpy as np
import pandas as pd
from _benchmark import N
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

NAME = "fig2a_fan"
QUANTILES = ("q10", "q25", "q50", "q75", "q90")


def main():
    d = pd.read_csv(B.FROZEN / "fig2a_fan_data.csv").sort_values(["date", "slot"])
    t = d.x_days_from_monday.to_numpy()
    q = {k: d[f"{k}_kwh"].to_numpy() for k in QUANTILES}
    days = pd.to_datetime(d.date.unique())
    assert len(days) == 7 and len(d) == 7 * 48

    fig, ax = N.panel("full", B.ROW["a"], legend_rows=B.LEGEND_ROWS["a"])
    N.style_axis(ax)
    blue = N.ROLE["foundation"]
    lw = N.LW["secondary"]
    for day in range(7):  # one forecast per day
        part = slice(48 * day, 48 * (day + 1))
        for lo, hi in (("q10", "q90"), ("q25", "q75")):  # 50% band on top of the 80% band
            ax.fill_between(
                t[part], q[lo][part], q[hi][part], color=blue, alpha=N.BAND_ALPHA, lw=0, zorder=1
            )
        ax.plot(t[part], q["q50"][part], color=blue, lw=lw, zorder=2)
    ax.plot(t, d.observed_kwh, color=N.OBSERVED, lw=lw, zorder=3)

    ax.set_xlim(0, 7)
    ax.set_xticks(np.arange(8))  # local midnights
    ax.set_xticklabels([])
    ax.set_xticks(np.arange(7) + 0.5, minor=True)  # day names centred on each day
    ax.set_xticklabels([f"{x:%a} {x.day} {x:%b}" for x in days], minor=True)
    ax.tick_params(axis="x", which="minor", length=0)
    ax.set_ylim(0, 4)
    ax.set_yticks(np.arange(0, 5))
    ax.set_xlabel(N.LABELS["local_time"])
    ax.set_ylabel(N.LABELS["import_kwh"])

    inner = 1 - (1 - N.BAND_ALPHA) ** 2  # what the eye sees where the two bands overlap
    handles = [
        Line2D([], [], color=N.OBSERVED, lw=lw),
        Line2D([], [], color=blue, lw=lw),
        Patch(facecolor=blue, alpha=inner, lw=0),
        Patch(facecolor=blue, alpha=N.BAND_ALPHA, lw=0),
    ]
    N.legend_below(fig, handles, ["observed", "median forecast", "50% interval", "80% interval"])
    data = d.drop(columns=["site"])  # anonymous index, but no site identifier leaves the panel
    N.save(fig, NAME, data=data)


if __name__ == "__main__":
    main()
