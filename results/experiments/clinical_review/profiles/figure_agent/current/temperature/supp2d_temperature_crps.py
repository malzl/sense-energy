"""Supplementary Fig. 2d: change in CRPS when the issued temperature forecast joins the calendar.

Brief: ``../temperature_brief.md`` (22 December 2026). Groups, colours, marks and estimator are those
of ``focused/figure_code/temperature_crps.py`` (kept unchanged, read only). One comparison only:
``issued_minus_calendar``, for the violins, points, means and intervals alike. Chronos-3 Large, next
calendar day, 13 quantiles; negative values mean a lower score with the temperature forecast.

- Points: one per site (77; 76 in cold spells), from ``focused/figure_code/cache``.
- Diamond and bar: published mean and central 95 % of 3,999 estimates with random weights on 14-day
  blocks (``weather/temperature_crps_data.csv``); means asserted equal to the mean of the points.
- "moderate days" is the article's name for the earlier label "middle range".
- The plot area keeps the size of the earlier panel, so its x axis stays level with panel c's; the
  key of two comparisons is gone.
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.dont_write_bytecode = True
ROOT = HERE.parents[6]
sys.path.insert(0, str(ROOT / "results/papers/clinical_forecasting/focused/figure_code"))

import temperature_crps as old  # noqa: E402

F, N = old.F, old.N
N.OUT = HERE / "out"
NAME = "temperature_crps_calendar"
METRIC = "issued_minus_calendar"
ROWS = dict(old.ROWS, middle="moderate days")
XLIM = (-7.2, 1.6)  # all site values (-6.73 to +1.25), nothing clipped
BRIEF = {  # sites, change, 95 % interval
    "all": (77, -0.54, -0.64, -0.47),
    "middle": (77, -0.47, -0.54, -0.41),
    "cold": (77, -0.86, -1.10, -0.67),
    "hot": (77, -0.74, -1.07, -0.48),
    "cold_spell": (76, -0.81, -1.19, -0.64),
    "hot_spell": (77, -0.80, -1.17, -0.56),
}


def main():
    assert old.CACHE.exists()
    sites = pd.read_csv(old.CACHE).query("metric == @METRIC")
    pub = pd.read_csv(N.DRAFT / "weather/temperature_crps_data.csv")
    pub = pub[pub.metric.eq(METRIC)].set_index("group").loc[list(ROWS)]
    assert XLIM[0] < sites.value.min() and sites.value.max() < XLIM[1]

    fig, ax = N.panel("half", F.FIG4_ROW2, left=F.LEFT_FOREST_ONE_LINE, legend_rows=1)
    N.style_axis(ax, grid="x")
    N.reference(ax, x=0.0)
    for k, (group, r) in enumerate(pub.iterrows()):
        v = sites.loc[sites.group.eq(group), "value"]
        assert (len(v), *np.round([r.estimate, r.lo, r.hi], 2)) == BRIEF[group], group
        assert len(v) == r.sites and (v < 0).sum() == r.sites_negative
        np.testing.assert_allclose(v.mean(), r.estimate, atol=1e-7)
        N.distribution(ax, k, v, old.COLOUR[group], width=old.VIOLIN, horizontal=True, median=False,
                       mean=r.estimate, ci=(r.lo, r.hi), point_size=1.5, seed=k)  # fmt: skip
        print(f"{ROWS[group]:14s} n={len(v)}  {r.estimate:.2f} [{r.lo:.2f}, {r.hi:.2f}]  "
              f"sites {v.min():.2f} to {v.max():+.2f}, {(v < 0).sum()} below zero")  # fmt: skip
    drawn = sum(len(c.get_offsets()) for c in ax.collections if len(c.get_offsets()) > 1)
    assert drawn == len(sites) == 461, drawn
    F.row_axis(ax, list(ROWS.values()))
    ax.set_xlim(*XLIM)
    ax.set_xticks(range(-7, 2))
    ax.set_xlabel(N.LABELS["crps_change"])

    keep = ["sites", "sites_negative", "site_days", "dates", "blocks", "estimate", "lo", "hi"]
    data = pd.concat([
        sites.assign(row=sites.group.map(ROWS), kind="site"),
        pub.reset_index().assign(row=list(ROWS.values()), kind="published_mean"),
    ])[["kind", "row", "group", "metric", "value", *keep]]  # fmt: skip
    N.save(fig, NAME, data=data)


if __name__ == "__main__":
    main()
