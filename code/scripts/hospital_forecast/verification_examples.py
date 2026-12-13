"""Reproduce the observed-day example and pooled warning/peak tests in the briefing."""

import numpy as np
import pandas as pd
from design import DATES, TZ, load, positions
from engineered_scores import SitePanel
from horizon_design import LEADS, path_for


def training_meter(arrays):
    local = pd.to_datetime(arrays["utc"], unit="ns", utc=True).tz_convert(TZ)
    days = local.tz_localize(None).normalize()
    start, end = DATES["main"][:2]
    keep = (days >= start) & (days <= end)
    return local, arrays["y"][keep].astype(float), local[keep]


def example_day(test, arrays, panel, grid):
    """Choose using weekday, data completeness and pre-test site size only."""
    local, train, train_clock = training_meter(arrays)
    means = np.nanmean(train, axis=0)
    complete = test.n.eq(48) & (panel.mask.sum(axis=1) == 48)
    cases = test.loc[complete & test.day.dt.weekday.eq(2)].copy()
    cases = cases.loc[cases.day.eq(cases.day.min())].copy()
    cases["distance_from_median"] = np.abs(means[cases.j] - np.median(means))
    row = cases.sort_values(["distance_from_median", "j"]).iloc[0]
    j, first, last = row.j, row["first"], row["last"]
    t = first + np.arange(48)
    before = np.arange(first - 48, last + 1)
    h = 100 / means[j]
    target = pd.DataFrame(
        {
            "hour": np.arange(48) / 2,
            "meter": h * arrays["y"][t, j],
            "median": h * grid[row.name, :48, 6],
            "lower": h * grid[row.name, :48, 1],
            "upper": h * grid[row.name, :48, -2],
            "last_reading": h
            * arrays["y"][: last + 1, j][np.isfinite(arrays["y"][: last + 1, j])][-1],
            "weekly_persistence": h * arrays["hist"][t - 336, j],
        }
    )
    # Match the empirical median of the archived site / local weekday / half-hour climatology.
    slot = train_clock.dayofweek * 48 + train_clock.hour * 2 + train_clock.minute // 30
    target["climatology"] = (
        h
        * pd.Series(train[:, j])
        .groupby(slot)
        .median()
        .reindex(local[t].dayofweek * 48 + local[t].hour * 2 + local[t].minute // 30)
        .to_numpy()
    )
    history = pd.DataFrame({"hour": (before - first) / 2, "meter": h * arrays["y"][before, j]})
    return history, target, row, h * grid[row.name, :48].astype(float)


def warning_counts(observed, threshold, q):
    event = observed > threshold
    rows = []
    for label, warning in [
        ("median", q[:, 6] > threshold),
        ("upper90", q[:, -2] > threshold),
        ("always", np.ones_like(event)),
    ]:
        hits = np.count_nonzero(warning & event)
        missed = np.count_nonzero(~warning & event)
        false = np.count_nonzero(warning & ~event)
        correct_quiet = np.count_nonzero(~warning & ~event)
        assert hits + missed + false + correct_quiet == len(observed)
        rows.append(
            dict(
                rule=label,
                hits=hits,
                misses=missed,
                false_alarms=false,
                correct_quiet=correct_quiet,
                event_detection=100 * hits / (hits + missed),
                positive_predictive_value=100 * hits / (hits + false),
                critical_success_index=100 * hits / (hits + missed + false),
            )
        )
    return rows


def complete_peak_days(test, arrays, panel):
    # Standard-length local days allow a one-to-one mapping from slot to local clock time.
    keep = test.n.eq(48) & (panel.mask.sum(axis=1) == 48)
    target, _ = positions(test.loc[keep])
    sites = test.loc[keep, "j"].to_numpy()
    obs = arrays["y"][target[:, :48], sites[:, None]]
    return keep, sites, obs


def peak_errors(obs, forecast):
    """Return size and clock errors; ties use first maxima or the nearest tied pair."""
    obs_ties = obs == obs.max(axis=1, keepdims=True)
    peak = forecast.max(axis=1)
    timing = np.abs(forecast.argmax(axis=1) - obs.argmax(axis=1)) / 2
    forecast_ties = forecast == peak[:, None]
    slots = np.arange(obs.shape[1])
    previous_max = np.maximum.accumulate(np.where(obs_ties, slots, -len(slots)), axis=1)
    next_max = np.minimum.accumulate(np.where(obs_ties, slots, 2 * len(slots))[:, ::-1], axis=1)[
        :, ::-1
    ]
    distance = np.minimum(slots - previous_max, next_max - slots)
    nearest = np.where(forecast_ties, distance, len(slots)).min(axis=1) / 2
    return abs(peak - obs.max(axis=1)), timing, nearest


def peak_scores(test, arrays, panel, out):
    keep, sites, obs = complete_peak_days(test, arrays, panel)
    rows = []
    for lead in LEADS:
        path = path_for(out, "chronos2_load", lead)
        forecast = np.load(path, mmap_mode="r")[keep, :48, 6]
        error, timing, nearest = peak_errors(obs, forecast)
        height = (
            pd.DataFrame({"site": sites, "error": error, "observed": obs.max(axis=1)})
            .groupby("site")
            .sum()
        )
        rows.append(
            dict(
                lead=lead,
                full_site_days=len(obs),
                sites=height.shape[0],
                target_dates=test.loc[keep, "day"].nunique(),
                median_abs_timing_hours=np.median(timing),
                first_peaks_within_1h_pct=100 * np.mean(timing <= 1),
                any_tied_peaks_within_1h_pct=100 * np.mean(nearest <= 1),
                peak_nmae=100 * (height.error / height.observed).mean(),
            )
        )
    return pd.DataFrame(rows)


def main():
    out, keys, arrays = load("main")
    test = keys.loc[keys.split.eq("test")].reset_index(drop=True)
    panel = SitePanel(test, arrays)
    assert len(panel.y) == 239703 and panel.ns == 77 and panel.dates == 69
    _, train, _ = training_meter(arrays)
    threshold = np.nanquantile(train, 0.9, axis=0)
    row, _ = np.where(panel.mask)
    threshold = threshold[test.j.to_numpy()[row]]
    q = np.load(path_for(out, "chronos2_load", 1), mmap_mode="r")
    warnings = pd.DataFrame(warning_counts(panel.y, threshold, q[panel.mask]))
    directory = out / "classic_benchmark"
    for name, table in [
        ("high_demand_warnings", warnings),
        ("peak_height_and_time", peak_scores(test, arrays, panel, out)),
    ]:
        temp = directory / (name + ".tmp")
        table.to_csv(temp, index=False)
        temp.replace(directory / (name + ".csv"))


if __name__ == "__main__":
    main()
