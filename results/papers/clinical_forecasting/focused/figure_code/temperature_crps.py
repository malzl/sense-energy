"""Fig. 5d (weather figure, last panel): change in CRPS with daily temperature forecasts relative
to typical temperatures, by forecast conditions: distribution across sites with the published
mean and 95% interval.

Estimator (``weather/temperature.py``, ``Study.report``; the source of the draft's numbers):
for each site, CRPS of Chronos-3 Large one day ahead summed over the observed half-hours of the
condition's site-days, divided by the number of those half-hours and by the site's
estimation-period mean import (x 100): a site mean over half-hours. The published estimate is
the EQUAL-SITE MEAN of these site values (``sites.mean()``), not a pool over site-days, so the
mean of each distribution drawn here equals the published estimate exactly (asserted). The 95%
interval is the published one: central 95% of 3,999 estimates with independent mean-one
exponential weights on the 25 fourteen-day blocks (``weather/temperature_crps_data.csv``).

Site values: not archived, so ``site_values`` recomputes them with the draft's own code (the
``Study`` class of ``weather/temperature.py``: same panel, forecasts, thresholds and spells) and
caches them in ``cache/temperature_crps_sites.csv`` (one row per site and condition, no site
identifier). Asserted: equal-site means and counts of sites with a reduction equal
``weather/temperature_crps_data.csv``.

Conditions in a fixed order: all days, middle range (between the site's 10th and 90th percentiles
of the daily mean temperature forecast over June 2023 to May 2025; ``middle`` in the source), cold
and hot days, cold and hot spells (at least three consecutive such days at a site).

Encoding: one row per condition; violin and points (one per site) in N.TEMPERATURE cold/hot for
cold and hot rows, neutral grey otherwise; published mean and 95% interval as N.MEAN_MARKER on
N.INTERVAL. Small grey secondary mark under each row: the published change relative to the
calendar alone (mean and 95% interval; no table of the draft reports these by condition, so they
stay in the panel). Dashed line: no change.
"""

import importlib.util
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import _fig45 as F  # noqa: E402
import _nature as N  # noqa: E402

ROWS = {
    "all": "all days",
    "middle": "middle range",  # not "middle 80%": thresholds from earlier years (77.6% of site-days)
    "cold": "cold days",
    "hot": "hot days",
    "cold_spell": "cold spells",
    "hot_spell": "hot spells",
}
COLOUR = {
    "all": N.SECONDARY,
    "middle": N.SECONDARY,
    "cold": N.TEMPERATURE["cold"],
    "hot": N.TEMPERATURE["hot"],
    "cold_spell": N.TEMPERATURE["cold"],
    "hot_spell": N.TEMPERATURE["hot"],
}
MAIN, SECOND = "issued_minus_typical", "issued_minus_calendar"
CACHE = N.HERE / "cache/temperature_crps_sites.csv"
SOURCE = N.DRAFT / "weather/temperature.py"
# Secondary mark (change relative to the calendar alone): local constants, not in _nature.
SECOND_OFFSET = 0.40  # below the row centre (row units; the violin spans +-0.30)
SECOND_INK = "#7A7A7A"
SECOND_MARKER = dict(
    marker="D",
    markersize=2.2,
    markerfacecolor=SECOND_INK,
    markeredgecolor=SECOND_INK,
    markeredgewidth=0.0,
    linestyle="none",
    zorder=5,
)
SECOND_INTERVAL = dict(color=SECOND_INK, linewidth=0.6, solid_capstyle="butt", zorder=4)
VIOLIN = 0.60  # violin width (row units)
XLIM = (-7.2, 0.6)  # full range of the site values (linear; no clipping)


def site_values() -> pd.DataFrame:
    """Site value of each condition and comparison, computed as in ``Study.report``."""
    if CACHE.exists():
        return pd.read_csv(CACHE)
    spec = importlib.util.spec_from_file_location("weather_temperature_study", SOURCE)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    s = module.Study()  # loads the v2 panel and scores the three archived forecasts
    s.classify("temperature")
    masks = {
        "all": s.middle | s.cold | s.hot,
        "middle": s.middle,
        "cold": s.cold,
        "hot": s.hot,
        "cold_spell": s.runs("temperature", "cold", s.cold)[0],
        "hot_spell": s.runs("temperature", "hot", s.hot)[0],
    }
    rows = []
    for group, keep in masks.items():
        m = keep[s.d, s.j] & (s.n > 0)
        slots = np.bincount(s.j[m], weights=s.n[m], minlength=s.nsites)
        used = slots > 0
        for metric in (MAIN, SECOND):
            total = np.bincount(s.j[m], weights=s.total[metric][m], minlength=s.nsites)
            value = total[used] / slots[used]
            rows += [dict(group=group, metric=metric, value=v) for v in np.sort(value)]
    d = pd.DataFrame(rows)
    CACHE.parent.mkdir(exist_ok=True)
    d.to_csv(CACHE, index=False, float_format="%.10g")
    return d


def main():
    sites = site_values()
    pub = pd.read_csv(N.DRAFT / "weather/temperature_crps_data.csv").set_index(["group", "metric"])
    for (group, metric), v in sites.groupby(["group", "metric"]).value:
        r = pub.loc[(group, metric)]
        assert len(v) == r.sites and (v < 0).sum() == r.sites_negative, (group, metric)
        np.testing.assert_allclose(v.mean(), r.estimate, atol=1e-7)
    # Cited in the results: 0.75 (cold spells), 0.78 (hot spells), 0.42 (middle range);
    # supplement: [0.58, 1.15] and [0.52, 1.18].
    cited = {
        "cold_spell": (-0.75, -1.15, -0.58),
        "hot_spell": (-0.78, -1.18, -0.52),
        "middle": (-0.42, -0.49, -0.36),
    }
    for group, numbers in cited.items():
        r = pub.loc[(group, MAIN)]
        assert tuple(np.round([r.estimate, r.lo, r.hi], 2)) == numbers
    v = sites.loc[sites.metric.eq(MAIN), "value"]
    assert v.min() > XLIM[0] and v.max() < XLIM[1], (v.min(), v.max())

    fig, ax = N.panel("half", F.FIG4_ROW2, left=F.LEFT_FOREST_ONE_LINE, legend_rows=1)
    N.style_axis(ax, grid="x")
    N.reference(ax, x=0.0)
    for k, group in enumerate(ROWS):
        r, c = pub.loc[(group, MAIN)], pub.loc[(group, SECOND)]
        values = sites.loc[sites.group.eq(group) & sites.metric.eq(MAIN), "value"]
        N.distribution(
            ax,
            k,
            values,
            COLOUR[group],
            width=VIOLIN,
            horizontal=True,
            mean=r.estimate,
            ci=(r.lo, r.hi),
            median=False,
            point_size=1.5,
            seed=k,
        )
        y = k + SECOND_OFFSET
        ax.plot([c.lo, c.hi], [y, y], **SECOND_INTERVAL)
        ax.plot([c.estimate], [y], **SECOND_MARKER)
    F.row_axis(ax, list(ROWS.values()))
    ax.set_ylim(len(ROWS) - 0.5 + 0.12, -0.5)
    ax.set_xlim(*XLIM)
    ax.set_xticks(range(-7, 1))
    ax.set_xlabel(N.LABELS["crps_change"])

    # The legend names the two comparisons: sites, mean and 95% CI relative to typical
    # temperatures (violin with the white diamond), and the mean and 95% CI relative to the
    # calendar alone (grey mark).
    handles = [
        (
            Patch(facecolor=N.SECONDARY, alpha=0.22, linewidth=0),
            Line2D([], [], **N.INTERVAL),
            Line2D([], [], **N.MEAN_MARKER),
        ),
        (Line2D([], [], **SECOND_INTERVAL), Line2D([], [], **SECOND_MARKER)),
    ]
    N.legend_below(fig, handles, ["vs typical temperatures", "vs calendar alone"])

    out = sites.assign(row=sites.group.map(ROWS), kind="site")
    means = pub.loc[[(g, m) for g in ROWS for m in (MAIN, SECOND)]].reset_index()
    means = means.assign(row=means.group.map(ROWS), kind="published_mean")
    cols = [
        "kind",
        "row",
        "group",
        "metric",
        "value",
        "estimate",
        "lo",
        "hi",
        "sites",
        "sites_negative",
        "site_days",
        "dates",
        "blocks",
        "max_block_share",
    ]
    N.save(fig, "temperature_crps", data=pd.concat([out, means], ignore_index=True)[cols])


if __name__ == "__main__":
    main()
