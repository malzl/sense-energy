"""Fig. 6c: gain from issued over typical temperature, one day ahead.

Each row is one paired comparison within one model, one date set and one weather product (the
ECMWF control forecast issued at 00 UTC on the issue date, TIGGE archive, against the site's
typical value for that half-hour and day of the year, leave-own-year-out). Both arms include the
holiday calendar and meter history; for LightGBM both variants used the same training dates,
validation dates and tuning budget (``trees_d01.json``). Rows name the model, the target-date
year and the number of dates. Only day 1 has archived temperature arms; no other day is drawn.

Per row: one point per site (77) with the site's mean gain (typical minus issued CRPS,
percentage points; positive favours the issued forecast), a light density, the median (short
line), the equal-site mean (diamond) and its 95 % interval (common 14-day calendar blocks across
sites, 3,999 draws, seed 413), from ``data/fig6c_summary.csv`` and ``data/fig6c_sites.csv``.
"""

import pandas as pd
from _fig6 import CHRONOS, DATA, GAIN, HALF, LIGHTGBM, N, axes_mm, figure

NAME = "fig6c_weather"
HEIGHT = 60.0
AX = dict(x=27.5, y=17.0, w=50.5, h=36.0)
ROWS = [  # comparison, colour, label
    ("chronos_test", CHRONOS, "Chronos-3 Large\n2025/26, {dates} dates"),
    ("chronos_earlier", CHRONOS, "Chronos-3 Large\n2024/25, {dates} dates"),
    ("lightgbm_refit", LIGHTGBM, "LightGBM, refitted\n2025/26, {dates} dates"),
    ("lightgbm_fixed", LIGHTGBM, "LightGBM, fitted once\n2025/26, {dates} dates"),
]
Y = [3.35, 2.35, 1.0, 0.0]  # a small gap between the two models


def main():
    summary = pd.read_csv(DATA / "fig6c_summary.csv").set_index("comparison")
    sites = pd.read_csv(DATA / "fig6c_sites.csv")
    assert summary.lead_days.eq(1).all() and summary.sites.eq(77).all()
    assert sites.groupby("comparison").size().eq(77).all()

    fig = figure(HALF, HEIGHT)
    ax = axes_mm(fig, **AX)
    N.reference(ax, x=0.0)
    labels = []
    for (key, colour, label), y in zip(ROWS, Y, strict=True):
        r = summary.loc[key]
        v = sites.loc[sites.comparison.eq(key), "gain"].to_numpy()
        assert abs(v.mean() - r.gain) < 1e-6
        N.distribution(ax, y, v, colour, width=0.78, mean=r.gain, ci=(r.lo, r.hi), horizontal=True,
                       point_size=1.5, seed=7)  # fmt: skip
        labels.append(label.format(dates=int(r.dates)))
    ax.set_yticks(Y)
    ax.set_yticklabels(labels)
    ax.tick_params(axis="y", length=0)
    ax.spines["left"].set_visible(False)
    ax.set_ylim(-0.6, Y[0] + 0.6)
    lo = min(sites.gain.min(), summary.lo.min())
    hi = max(sites.gain.max(), summary.hi.max())
    assert lo > -1.0 and hi < 3.0, (lo, hi)
    ax.set_xlim(-1.0, 3.0)
    ax.set_xticks([-1, 0, 1, 2, 3])
    ax.set_xlabel(GAIN, labelpad=2)
    data = pd.concat(
        [sites.assign(part="site"), summary.reset_index().assign(part="summary")], ignore_index=True
    )
    N.save(fig, NAME, data=data)


if __name__ == "__main__":
    main()
