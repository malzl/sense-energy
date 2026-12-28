"""Numerical, scope and output checks for the site and covariate analyses."""

import argparse
import re

import numpy as np
import pandas as pd
from cohort import OUT
from lag_forecast import score_shift
from score import crps13
from site_analysis import NATIVE


def check_scores():
    # A grid of 13 has a different median index from the 103-level grid.
    # Check clipped, rescaled and shifted quantile functions independently.
    rng = np.random.default_rng(413)
    for count in (13, 103):
        p = np.linspace(0.01, 0.99, count)
        p[count // 2] = 0.5
        q = np.sort(rng.normal(1, 2, size=(4, 48, count)), axis=2).clip(min=0)
        q[0, 0] = 0
        y = rng.exponential(size=q.shape[:2])
        y[0, 1] = np.nan
        valid = np.isfinite(y)
        offset = rng.normal(size=y.shape)
        multiplier = rng.uniform(0.7, 1.3, size=y.shape)
        value = score_shift(y, q, p, offset, multiplier)
        centre = q[:, :, count // 2]
        adjusted = np.maximum(
            0, (centre + offset)[:, :, None] + (q - centre[:, :, None]) * multiplier[:, :, None]
        )
        reference = crps13(y[valid], adjusted[valid], p)
        np.testing.assert_allclose(value[valid], reference, rtol=1e-10, atol=1e-10)
        assert not value[~valid].any()


def data(relative):
    return pd.read_csv(OUT / (relative + ".csv"))


def check_sites():
    bench = data("sites/scores")
    main = bench[bench.model == NATIVE]
    for metric in ["crps", "mae", "coverage", "width", "mae_kw", "bias"]:
        for _, frame in main.groupby("dimension"):
            assert frame.sites.sum() == 77 and frame.slots.sum() == 1199016
            assert frame.days.sum() == 25206
            np.testing.assert_allclose(
                np.average(frame[metric], weights=frame.sites),
                main.loc[main.dimension == "all", metric].item(),
                rtol=1e-7,
            )
    sub = data("sites/internal_points")
    assert len(sub) == 77 and sub.floor_m2.notna().sum() == 62
    assert (sub.chp == "Reported units").sum() == 11 and (sub.chp == "Unknown").sum() == 20
    assert not set(sub.columns) & {
        "j",
        "site",
        "trust",
        "postcode",
        "site_code",
        "latitude",
        "longitude",
    }
    assert (sub.temperature_gain > 0).all()
    g = data("sites/clusters/score_groups")
    ref = main[main.dimension == "cluster"].merge(
        g[g["sample"] == "All"], left_on="category", right_on="cluster"
    )
    assert len(ref) == 4
    np.testing.assert_allclose(ref.crps_x, ref.crps_y, rtol=1e-7)
    alerts = data("sites/width_alerts")
    assert alerts.eligible.eq(23001).all() and alerts.sites.max() <= 77
    assert data("sites/width_pairs").query("dimension=='all'").pairs.eq(5551).all()
    lgb = data("type_lgb/scores")
    pair = data("type_lgb/paired").query("group=='all' & block_days==14")
    m = lgb[lgb.group == "all"].set_index("model")
    for col, name in [
        ("crps_scaled_pct", "crps"),
        ("mae_scaled_pct", "mae"),
        ("coverage80_pct", "coverage80"),
    ]:
        delta = m.loc["lgb_long_temp_class", col] - m.loc["lgb_long_temp", col]
        np.testing.assert_allclose(
            delta, pair.loc[pair.metric == name, "delta_pp"].item(), atol=1e-7
        )
    np.testing.assert_allclose(
        m.loc["lgb_long_temp", "crps_scaled_pct"],
        bench.query("dimension=='all' & model=='lgb_long_temp' & lead==1").crps.item(),
    )
    assert len(data("native/profile_leads")) == 336
    schedule = data("cadence/baseline_refresh_leads")
    assert (
        set(schedule.refresh_h) == {0.5, 1, 3, 6, 12, 24}
        and schedule.groupby("refresh_h").size().eq(336).all()
    )
    daily = data("native/daily_targets")
    assert len(daily) == 63 and daily.groupby(["target", "lead"]).days.nunique().eq(1).all()
    print("Scores, service labels, site summaries, schedules and daily targets agree.")


def check_comparisons(forecast_air):
    tables = [
        "lags/forecast",
        "lags/forecast_spread",
        "pollen/forecast_location",
        "pollen/forecast_location_scale",
    ]
    if forecast_air:
        tables += ["air/forecast_location", "air/forecast_location_scale", "air/summer"]
        assert data("air/group_support").tier_test_slots.item() == 1199016
        assert len(data("air/groups")) == 18
    for path in tables:
        t = data(path)
        # Multiple rows may reuse a fit to compare it to different references.
        assert not t.duplicated(["group", "arm"]).any()
        assert t.groupby("group").slots.nunique().eq(1).all()
        paired = t.merge(
            t[["group", "arm", "crps"]],
            left_on=["group", "reference"],
            right_on=["group", "arm"],
            validate="many_to_one",
        )
        assert len(t) == len(paired)
        np.testing.assert_allclose(paired.delta, paired.crps_x - paired.crps_y, atol=1e-5)
        baseline = t.query("group=='all' & arm=='frozen'").iloc[0]
        summer = path.startswith("pollen") or path == "air/summer"
        assert baseline.slots == (323780 if summer else 1199016)
        np.testing.assert_allclose(baseline.crps, 7.6935087 if summer else 7.92726817, atol=1e-6)
    print("Paired comparisons agree on support, scores and direction.")


def descriptive(air):
    profile = data("context_groups")
    assert profile.groupby("dimension").sites.sum().eq(77).all()
    slopes = data("context_temperature")
    main = slopes.query("dimension=='all' & hours=='day'")
    assert len(main) == 2 and main.paired_sites.eq(75).all()
    assert main.higher_in_summer.eq(62).all()
    checks = data("summer_check")
    pool = checks[(checks.group == "Acute") & (checks["sample"] == "Pooled")]
    assert len(pool) == 4 and pool.positive_afternoon.eq(11).all()
    calendar = pool[pool.adjustment == "Calendar"].set_index("source")
    ref = slopes.query("category=='Acute' & hours=='afternoon'").set_index("source")
    np.testing.assert_allclose(calendar.afternoon, ref.loc[calendar.index, "summer_all"], rtol=1e-6)
    visits = data("activity_matched")
    common = visits[(visits["sample"] == "Matched") & (visits["transform"] == "levels")]
    assert len(common) == 4 and common.site_days.eq(7666).all() and common.sites.eq(23).all()
    check_relationships(checks)
    estate = data("estate_patterns_area")
    assert (
        estate.loc[(estate.group == "All") & (estate.measure == "import_kw"), "sites"].item() == 62
    )
    print("Part I activity, estate, context and seasonal checks passed.")
    if air:
        audit = data("air/audit").iloc[0]
        assert audit.runs == 714 and audit.hours == 714 * 24 and audit.missing_runs == 0
        pd.testing.assert_frame_equal(data("air/geo"), data("pollen/geo"))
        assert data("air/coverage").groupby("species").dates.sum().eq(714).all()
        parts = data("air/variability").filter(regex="^pct_")
        np.testing.assert_allclose(parts.sum(1), 100, atol=1e-5)
        assert len(parts) == 12
        obs = data("air/associations")
        assert obs.loc[obs.model == "single", "p_holm"].count() == 24
        assert obs.loc[obs.model == "adjust_shared"].shape[0] == 24
        assert (pd.to_datetime(obs["last"]) < "2025-06-01").all()
        print("CAMS dates, cells and descriptive regressions agree.")


def check_relationships(summer):
    from relationships import compare

    # A two-way tie at the low end must average the two outcomes. Neither
    # the singleton nor the constant month enters the denominator.
    example = pd.DataFrame(
        [
            (day, 1, i, 2 * i + 1)
            for day in pd.date_range("2024-01-01", "2024-10-31", freq="W-MON")
            if (i := (day.day - 1) // 7) < 4
        ],
        columns=["day", "j", "context", "imports"],
    )
    example.loc[example.context == 1, "context"] = 0
    example.loc[example.day.dt.month == 9, "context"] = 3
    example = example.iloc[:-3]
    toy = pd.DataFrame(compare(example, "context", ["imports"], "Example"))
    assert toy.cells.eq(8).all() and toy.site_days.eq(32).all()
    np.testing.assert_allclose(toy.loc[toy.metric == "imports", "median"], [50, 175, 125])

    activity = data("activity").iloc[0]
    for name in ("activity_contrasts", "activity_extremes", "activity_december"):
        assert data(name).attribution.eq(activity.attribution).all()
    df = data("activity_contrasts").query("sample == 'All'")
    wk = df[df.period == "Weekend reduction"].set_index("metric")
    np.testing.assert_allclose(
        wk.loc[["visits", "imports"], "median"],
        [activity.median_visits_fall, activity.median_import_fall],
    )
    assert wk.loc["paired_gap", "positive"] == activity.sites_visits_fall_more
    months = df[(df.period != "Weekend reduction") & (df.metric == "visits")]
    assert months.site_days.sum() == 5568 and months.site_days.sum() + wk.site_days.min() == 7691
    assert months[months.period == "3"].sites.item() == 22
    dec = data("activity_december").set_index("metric")
    assert dec.loc["fixed_areas", "areas"] == 500
    np.testing.assert_allclose(dec["median"], [75.3, -0.2, 81.1, -1.0, 81.1, -1.0], atol=0.05)
    high = data("activity_extremes").query("group == 'All' & level == 'paired_change'")
    assert high.site_days.eq(7664).all() and high.cells.eq(1873).all()
    np.testing.assert_allclose(
        high.set_index("metric").loc[["visits", "daily"], "median"], [46.59, -0.02], atol=0.005
    )
    temp = data("temperature_contrasts")
    assert not temp.duplicated(["period", "group", "metric", "level"]).any()
    assert temp.loc[temp.metric == "peak_14_18", "median"].abs().le(100).all()
    ref = summer[(summer.source == "Issued") & (summer.adjustment == "Calendar")]
    check = temp.query("metric == 'afternoon' & level == 'paired_change'").merge(
        ref, left_on=["period", "group"], right_on=["sample", "group"], how="left", validate="1:1"
    )
    assert (
        len(check) == 9
        and check.site_days.eq(check.days).all()
        and check.sites_x.eq(check.sites_y).all()
    )
    acute = temp.query(
        "group == 'Acute' & level == 'paired_change' & period == 'Pooled'"
    ).set_index("metric")
    assert acute.cells.eq(327).all() and acute.loc["peak_14_18", "positive"] == 11
    np.testing.assert_allclose(
        acute.loc[["temperature_c", "afternoon", "peak_14_18"], "median"],
        [4.83, 12.68, 13.33],
        atol=0.005,
    )
    print("Paired visit and temperature panels agree with the underlying samples.")


def links():
    missing = []
    for p in OUT.rglob("*.md"):
        for ref in re.findall(r"\]\(([^\)]+)\)", p.read_text()):
            if not ref.startswith(("https://", "http://", "#")) and not (p.parent / ref).exists():
                missing.append((str(p), ref))
    assert not missing, missing
    print("Local profile links resolve.")


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--without-air", action="store_true")
    cli.add_argument("--background", action="store_true", help="Verify prior background results")
    cli.add_argument("--forecast-air", action="store_true", help="Include Part II air comparisons")
    args = cli.parse_args()
    descriptive(not args.without_air)
    if args.background or args.forecast_air:
        check_scores()
        check_sites()
        check_comparisons(args.forecast_air)
    if not args.without_air:
        links()
