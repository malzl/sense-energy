"""Figure 4a: change in site-scaled CRPS when one group of inputs is added, one day ahead.

Each row is a paired comparison on the same readings: the forecast with the input minus the
forecast without it, with its 95% interval. Below zero the input helped. Fixed order: the inputs of
the tree-based model (LightGBM), then the tests on foundation models. Filled markers: main test
(77 sites, 69 dates). Open markers: 2024 visit study (31 sites, 61 dates).

What each row compares
- LightGBM + calendar: time of day, weekday and bank-holiday flag, against the meter history only.
- LightGBM + temperature forecast: the issued ECMWF control forecast of temperature with its
  heating (below 15.5 C) and cooling (above 18 C) values, against meter and calendar.
- LightGBM + site visits, + road traffic (2024 visit study): against meter, calendar and
  temperature. 21 of the 31 sites have a road counter within 5 km, but a traffic value exists on
  only 45% of the test site-days (16 sites); elsewhere the input is missing.
- LightGBM + energy rating: the band of the Display Energy Certificate known at issue, with flags
  for a matched certificate and for mixed bands, against meter and calendar. All 77 sites; one
  band was known at issue for 51% of the readings (51 sites), elsewhere the band is missing.
- Chronos-2 + nearby meters: Chronos-2 (672 half-hours of history) shifted by a ridge correction;
  with the kriged recent changes of the 8 nearest sites against the site's own recent change only.
  This test did not use the tree-based model.
- Chronos-2 + calendar, + temperature forecast: known inputs of Chronos-2 (672 half-hours of
  history, 13 quantiles) against Chronos-2 on the meter history, on the 243,141 readings eligible
  one day ahead; 499 draws.
- Chronos-3 Large + observed temperature: every quantile of a site-day multiplied by a factor
  fitted on earlier dates to the observed (ERA5) temperature change, against the raw forecast.
- Chronos-3 Large + bank-holiday flag: a known holiday flag against no input, on 100 randomly
  drawn ordinary site-days (89 days, 60 sites); interval from 3,999 draws of whole days.
Other intervals: 999 draws of 14-day date blocks (25 blocks in the main test, 5 in the 2024
study, where draws that leave a site without readings are dropped).
"""

import _fig4 as F
import _paper as P
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D

TREE, CHRONOS2, LARGE = F.TREE_NAME, F.CHRONOS2[0], F.LARGE[0]
ALL_ONE_DAY = "main test dates, all readings eligible one day ahead"
ORDINARY = "100 ordinary site-days drawn at random from the test year"
WITH_TEMPERATURE = "meter history, calendar and temperature forecast"
OWN_CHANGE = "correction from the site's own recent change"


def one(frame, **where):
    """The single row of ``frame`` that matches all the given column values."""
    mask = np.logical_and.reduce([frame[k] == v for k, v in where.items()])
    assert mask.sum() == 1, where
    return frame[mask].iloc[0]


def entry(model, added, against, r, sample, support, unit="14-day date blocks", change="change"):
    """One row of the panel. ``r`` holds the estimate and its interval; ``support`` is
    (readings, sites, dates, bootstrap draws)."""
    readings, sites, dates, draws = (int(v) for v in support)
    return dict(
        model=model,
        input_added=added,
        compared_with=against,
        crps_change_points=r[change],
        lo=r.lo,
        hi=r.hi,
        sample=sample,
        readings=readings,
        sites=sites,
        dates=dates,
        resampled=unit,
        bootstrap_draws=draws,
    )


def rows():
    out = []
    tree = F.tree_changes()
    for name, against in (
        ("calendar", "meter history"),
        ("temperature forecast", "meter history and calendar"),
    ):
        r = one(tree, input=name, lead=1)
        support = (r.readings, r.sites, r.dates, r.draws)
        out.append(entry(TREE, name, against, r, F.MAIN_TEST, support))

    ladder = F.ladder_changes("all")
    for name, arm in (("site visits", "weather_visits"), ("road traffic", "weather_roads")):
        r = one(ladder, lead=1, model=arm, reference="weather")
        support = (r.readings, r.sites, r.dates, r.bootstrap_draws)
        out.append(entry(TREE, name, WITH_TEMPERATURE, r, F.VISIT_TEST, support))

    rating = pd.read_csv(P.STUDY / "dec_inputs/paired.csv")
    r = one(rating, sample="all", model="rating", reference="calendar", metric="site_ncrps")
    s = one(pd.read_csv(P.STUDY / "dec_inputs/scores.csv"), sample="all", model="rating")
    support = (s.rows, s.sites, r.dates, r.bootstrap_draws)
    out.append(entry(TREE, "energy rating", "meter history and calendar", r, F.MAIN_TEST, support))

    spatial = pd.read_csv(P.STUDY / "engineering/spatial_paired.csv")
    scores = pd.read_csv(P.STUDY / "engineering/spatial_scores.csv")
    r = one(spatial, lead=1, model="gp_matched_shrink", reference="own", metric="site_ncrps")
    s = one(scores, lead=1, model="gp_matched_shrink")
    support = (s.rows, s.sites, r.dates, r.bootstrap_draws)
    out.append(entry(CHRONOS2, "nearby meters", OWN_CHANGE, r, F.MAIN_TEST, support))

    # Chronos-2 with known inputs: 13 quantiles, 672 half-hours of history, all readings eligible
    # one day ahead (3,438 more than the readings common to the five leads); 499 draws.
    native = pd.read_csv(P.STUDY / "extended_pairs.csv")
    native = native[(native.group == "scheduled") & (native.measure == "CRPS, native")]
    cohort = pd.read_csv(P.STUDY / "probability.csv")
    cohort = cohort[(cohort.distribution == "native") & (cohort["sample"] == "full")]
    sites = one(cohort, model="chronos2_load", group="scheduled").sites
    for name, arm in (
        ("calendar", "chronos2_calendar"),
        ("temperature forecast", "chronos2_temp_only"),
    ):
        r = one(native, model=arm, reference="chronos2_load")
        support = (r.rows, sites, r.dates, 499)
        out.append(
            entry(CHRONOS2, name, "meter history", r, ALL_ONE_DAY, support, change="change_pp")
        )

    pooled = pd.read_csv(P.STUDY / "chronos3_pooled/paired.csv")
    r = one(pooled, lead=1, model="slope", reference="raw", metric="site_ncrps")
    raw = one(pd.read_csv(P.STUDY / "chronos3_pooled/scores.csv"), lead=1, model="raw")
    card = one(P.scores(), lead=1, model="large_c32768")
    assert abs(raw.site_ncrps - card.site_ncrps) < 1e-9  # the benchmark's readings
    support = (card.rows, card.sites, r.dates, r.bootstrap_draws)
    out.append(
        entry(LARGE, "observed temperature", "forecast without correction", r, F.MAIN_TEST, support)
    )

    flag = pd.read_csv(P.STUDY / "chronos3_calendar/paired.csv")
    r = one(flag, group="ordinary day", variant="flag", reference="uni")
    with np.load(P.STUDY / "chronos3_calendar/inputs.npz", allow_pickle=True) as a:
        pick = np.flatnonzero(a["group"] == 2)  # ordinary days
        days = zip(a["first"][pick], a["n"][pick], a["j"][pick], strict=True)
        seen = sum(int(np.isfinite(a["y"][f : f + n, j]).sum()) for f, n, j in days)
        support = (seen, len(set(a["j"][pick])), len(set(a["day"][pick].astype(str))), 3999)
    out.append(
        entry(LARGE, "bank-holiday flag", "no input", r, ORDINARY, support, unit="whole days")
    )
    return pd.DataFrame(out)


def main():
    data = rows()
    looks = {
        TREE: (F.TREE, F.TREE_MARKER),
        CHRONOS2: (F.FOUNDATION, F.CHRONOS2[2]),
        LARGE: (F.FOUNDATION, F.LARGE[2]),
    }
    # A wider gap separates the tree-based model from the foundation models.
    position = np.arange(len(data)) + np.where(data.model == TREE, 0.0, 0.6)
    fig, ax = P.st.figure(P.st.WIDE_SHORT)
    P.st.reference_line(ax, 0, axis="x")
    for y, r in zip(position, data.itertuples(index=False), strict=True):
        color, marker = looks[r.model]
        filled = r.sample != F.VISIT_TEST
        F.interval(ax, y, r.crps_change_points, r.lo, r.hi, color, marker, filled, horizontal=True)
    ax.set_yticks(position, [f"{r.model} + {r.input_added}" for r in data.itertuples()])
    ax.set_ylim(position[-1] + 0.6, -0.6)
    ax.set(
        xlim=(-0.65, 0.95),
        xticks=np.arange(-0.6, 0.91, 0.2),
        xlabel=F.CRPS_CHANGE + "; below zero is better",
    )
    P.st.style_axis(ax, grid="x", wide_short=True)
    ax.tick_params(axis="y", length=0)
    grey = P.ROLE_COLORS["rule"]
    handles = [Line2D([], [], **F.marker_style(grey, "o", filled)) for filled in (True, False)]
    labels = [F.MAIN_TEST, F.VISIT_TEST]
    P.st.add_bottom_legend(
        ax, handles=handles, labels=labels, lowercase=False, anchor_y=-0.23, bottom=0.31
    )
    fig.subplots_adjust(left=0.3, right=0.985, top=0.99)
    F.full_width(fig)
    P.save(fig, "fig4a_overview", data=data.round(5))


if __name__ == "__main__":
    main()
