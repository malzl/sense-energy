"""Join STATS19 occurrence times to archived forecasts and compare errors around collisions.

Run after traffic_collisions_data.py. The interval join stays in the ignored data tree.
"""

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
from scipy.spatial import cKDTree

from sense_energy.config import DATA_DIR, LOCAL_TZ, REPORTS_DIR
from sense_energy.experiments.features import _holiday_set

OFFSETS = (-28, -21, -14, -7, 7, 14, 21, 28)
METRICS = (
    "post_abs",
    "pre_abs",
    "change_abs",
    "post_signed",
    "post_peak_abs",
    "pre_signed",
    "change_signed",
)
SEED = 20261126
BLOCK = 28


def minute(timestamps):
    return pd.DatetimeIndex(timestamps).as_unit("s").asi8 // 60


def coverage(minutes, periods):
    result = np.zeros(len(minutes), dtype=np.int8)
    for left, right, code in periods:
        result[(minutes >= left) & (minutes < right)] = code
    return result


def counts(times, start, end):
    """Count recorded minutes in [start, end) for a sorted integer array."""
    return np.searchsorted(times, end) - np.searchsorted(times, start)


def weather_by_day():
    w = pd.read_parquet(
        DATA_DIR / "interim/weather_daily.parquet",
        columns=["site_code", "date", "t_mean", "precip_mm"],
    )
    w["date"] = pd.to_datetime(w.date)
    return {s: g.set_index("date")[["t_mean", "precip_mm"]] for s, g in w.groupby("site_code")}


def scoring_site(y, pred, eligible, scale, times, first):
    post = (times - first + 29) // 30
    pre = (times - first) // 30 - 4
    inside = (pre >= 0) & (post + 3 < len(y))
    p = np.clip(post[:, None] + np.arange(4), 0, len(y) - 1)
    b = np.clip(pre[:, None] + np.arange(4), 0, len(y) - 1)
    valid = inside & eligible[p].all(axis=1) & eligible[b].all(axis=1)
    delta = (y - pred) / scale * 100
    before = np.abs(delta[b]).mean(axis=1)
    after = np.abs(delta[p]).mean(axis=1)
    measures = np.column_stack(
        [
            after,
            before,
            after - before,
            delta[p].mean(axis=1),
            np.abs(y[p].max(axis=1) - pred[p].max(axis=1)) / scale * 100,
            delta[b].mean(axis=1),
            delta[p].mean(axis=1) - delta[b].mean(axis=1),
        ]
    )
    measures[~valid] = np.nan
    return measures


def compare(cases, nearby, y, pred, eligible, scale, grid, site_weather, periods):
    if cases.empty:
        return []
    times = cases.minute.to_numpy()
    local = pd.DatetimeIndex(cases.event_local)
    days = local.normalize()
    code = coverage(times, periods)
    # Isolated focal collisions ensure that the event, lead and follow-up periods
    # are not shared with another local collision. Matching controls must be clear too.
    isolated = counts(nearby, times - 240, times + 241) == 1

    def complete_source(t):
        return (coverage(t - 240, periods) == code) & (coverage(t + 240, periods) == code)

    case_scores = scoring_site(y, pred, eligible, scale, times, grid[0])
    ok = isolated & complete_source(times) & np.isfinite(case_scores).all(axis=1)
    holidays = list(_holiday_set(range(days.year.min() - 1, days.year.max() + 2)))
    case_holiday = np.isin(days.to_numpy(dtype="datetime64[D]"), holidays)
    case_weather = site_weather.reindex(days).to_numpy()
    control, wx_match = [], []
    for offset in OFFSETS:
        other = local + pd.DateOffset(days=offset)
        other_day = other.normalize()
        t = minute(other.tz_localize(LOCAL_TZ, ambiguous="NaT", nonexistent="NaT"))
        same_calendar = (
            (other.year == local.year)
            & (other.month == local.month)
            & (case_holiday == np.isin(other_day.to_numpy(dtype="datetime64[D]"), holidays))
        )
        clear = (counts(nearby, t - 240, t + 241) == 0) & complete_source(t)
        obs = scoring_site(y, pred, eligible, scale, t, grid[0])
        obs[~(same_calendar & clear & ok)] = np.nan
        control.append(obs)
        wx = site_weather.reindex(other_day).to_numpy()
        wx_match.append(
            np.all(np.isfinite(wx) & np.isfinite(case_weather), axis=1)
            & ((wx[:, 1] >= 1) == (case_weather[:, 1] >= 1))
            & (np.abs(wx[:, 0] - case_weather[:, 0]) <= 4)
        )
    comparison = np.stack(control, axis=1)
    out = []
    for spec, ctrl in [
        ("calendar", comparison),
        ("weather", np.where(np.stack(wx_match, axis=1)[:, :, None], comparison, np.nan)),
    ]:
        n = np.isfinite(ctrl[:, :, 0]).sum(axis=1)
        use = ok & (n >= 2)
        if not use.any():
            continue
        idx = np.flatnonzero(use)
        frame = cases.iloc[idx][
            ["site_code", "distance_m", "severity_code", "release_status", "event_local"]
        ].copy()
        frame["matching"] = spec
        frame["controls"] = n[use]
        frame["case_abs"] = case_scores[use, 0]
        ref = np.nansum(ctrl[use], axis=1) / n[use, None]
        frame["control_abs"] = ref[:, 0]
        frame[list(METRICS)] = case_scores[use] - ref
        out.append(frame)
    return out


def summarize(group):
    if group.empty:
        return {"events": 0}
    differences = group.loc[:, METRICS]
    dates = group.event_local.dt.normalize()
    day_grid = pd.date_range(dates.min(), dates.max())
    by_day = differences.groupby(dates).sum().reindex(day_grid, fill_value=0).to_numpy()
    n = dates.value_counts().reindex(day_grid, fill_value=0).to_numpy()
    rng = np.random.default_rng(SEED)
    starts = rng.integers(len(n), size=(2000, (len(n) + BLOCK - 1) // BLOCK))
    ix = ((starts[:, :, None] + np.arange(BLOCK)) % len(n)).reshape(2000, -1)[:, : len(n)]
    bootstrap = by_day[ix].sum(axis=1) / n[ix].sum(axis=1)[:, None]
    out = {
        "events": len(group),
        "sites": int(group.site_code.nunique()),
        "event_dates": int(dates.nunique()),
        "event_control_pairs": int(group.controls.sum()),
        "years": dates.dt.year.value_counts().sort_index().to_dict(),
        "observed_post_abs": group.case_abs.mean(),
        "matched_post_abs": group.control_abs.mean(),
        "equal_site_post_abs_contrast": group.groupby("site_code").post_abs.mean().mean(),
        "contrasts": {},
    }
    for i, m in enumerate(METRICS):
        out["contrasts"][m] = {
            "estimate": differences[m].mean(),
            "date_block_95": np.quantile(bootstrap[:, i], [0.025, 0.975]).tolist(),
        }
    return out


def main(
    collision_dir,
    join_path,
    report_path,
    forecast_path=None,
    forecast_label="Chronos-2 with prior-day IFS weather",
):
    manifest = json.loads((collision_dir / "manifest.json").read_text())
    periods = []
    for s in manifest["sources"]:
        if s["availability"] != "downloaded":
            continue
        start = pd.Timestamp(s["period_start"])
        end = pd.Timestamp(s["period_end"]) + pd.DateOffset(days=1)
        left, right = minute(pd.DatetimeIndex([start, end]).tz_localize(LOCAL_TZ))
        periods.append((left, right, 1 if s["status"] == "final" else 2))
    events = pd.read_parquet(collision_dir / "collisions.parquet")
    events = events.dropna(subset=["easting", "northing", "event_utc"]).copy()
    events["minute"] = minute(events.event_utc)
    files = forecast_path or REPORTS_DIR / "forecast_anatomy/forecasts_record_ifs.parquet"
    prediction = (
        pd.read_parquet(files, columns=["site_code", "target", "point"])
        .pivot(index="target", columns="site_code", values="point")
        .sort_index()
    )
    sites = prediction.columns.tolist()
    actual = pd.read_parquet(
        DATA_DIR / "processed/elec/site/wide_raw.parquet", columns=sites
    ).reindex(prediction.index)
    eligible = pd.read_parquet(
        REPORTS_DIR / "forecast_record/site_days.parquet",
        columns=["site_code", "day"],
        filters=[("model", "=", "chronos2_ifs")],
    )
    eligible = {s: pd.DatetimeIndex(g.day) for s, g in eligible.groupby("site_code")}
    location = (
        pd.read_parquet(DATA_DIR / "geo/sites_geo.parquet")
        .set_index("site_code")
        .loc[sites, ["eastings", "northings"]]
    )
    coords = events[["easting", "northing"]].to_numpy(dtype=float)
    distances, nearest = cKDTree(location.to_numpy()).query(coords, k=2)
    nearest_dist = distances[:, 0]
    tied_site = np.isclose(nearest_dist, distances[:, 1], rtol=0, atol=1e-8)
    events["site_code"] = location.index[nearest[:, 0]]
    events.loc[tied_site, "site_code"] = None
    events["distance_m"] = nearest_dist
    neighbours = cKDTree(coords).query_ball_point(location.to_numpy(), r=5000)
    weather = weather_by_day()
    clock = prediction.index.tz_convert(LOCAL_TZ).tz_localize(None)
    days = clock.normalize()
    issues = (
        (days - pd.DateOffset(days=1) + pd.DateOffset(hours=16, minutes=30))
        .tz_localize(LOCAL_TZ)
        .tz_convert("UTC")
    )
    grid = minute(prediction.index)
    if not np.all(np.diff(grid) == 30):
        raise ValueError("Stored forecast timestamps must form one regular UTC grid")
    code = coverage(grid, periods)
    lookback_known = (coverage(grid - 120, periods) > 0) & (code > 0)
    # An ordinary civil day has 48 clock intervals; drop any DST day with partial records.
    day_length = (
        (days + pd.DateOffset(days=1)).tz_localize(LOCAL_TZ) - days.tz_localize(LOCAL_TZ)
    ).total_seconds() / 1800
    comparisons, scale_rows = [], []
    join_path.parent.mkdir(parents=True, exist_ok=True)
    writer = None
    with TemporaryDirectory(dir=join_path.parent) as tmp:
        staged = Path(tmp) / join_path.name
        try:
            for j, s in enumerate(sites):
                e = events.iloc[neighbours[j]]
                dist = np.linalg.norm(
                    e[["easting", "northing"]].to_numpy(dtype=float) - location.loc[s].to_numpy(),
                    axis=1,
                )
                local_times = np.sort(e.loc[dist <= 1000, "minute"].to_numpy())
                all_times = np.sort(e.minute.to_numpy())
                groups = {
                    "within_500m": e.loc[dist <= 500, "minute"],
                    "within_1km": local_times,
                    "serious_fatal_1km": e.loc[
                        (dist <= 1000) & e.severity_code.isin([1, 2]), "minute"
                    ],
                    "ring_3_to_5km": e.loc[(dist > 3000) & (dist <= 5000), "minute"],
                }
                raw, pred = actual[s].to_numpy(), prediction[s].to_numpy()
                good = (
                    days.isin(eligible[s])
                    & (day_length == 48)
                    & np.isfinite(raw)
                    & np.isfinite(pred)
                )
                norm = np.mean(raw[good & (code == 1)])
                if not np.isfinite(norm) or norm <= 0:
                    raise ValueError(f"No final-period observed scale for {s}")
                frame = pd.DataFrame(
                    {
                        "site_code": s,
                        "target_utc": prediction.index,
                        "issue_utc": issues,
                        "local_day": days,
                        "actual_kwh": raw,
                        "forecast_kwh": pred,
                        "forecast_eligible": good,
                        "collision_release_status": pd.Categorical.from_codes(
                            code, ["unavailable", "final", "provisional"]
                        ),
                    }
                )
                for label, stamp in groups.items():
                    times = np.sort(stamp)
                    for window, delta, mask in [
                        ("interval", 0, code > 0),
                        ("preceding_2h", 120, lookback_known),
                    ]:
                        # Interval = [start, start+30min); past = (start−2h, start].
                        c = (
                            counts(times, grid, grid + 30)
                            if not delta
                            else counts(times, grid - delta + 1, grid + 1)
                        )
                        if c.max() > 32767:
                            raise ValueError("Collision count out of range")
                        frame[f"{label}_{window}"] = pd.arrays.IntegerArray(
                            c.astype("int16"), ~mask
                        )
                table = pa.Table.from_pandas(frame, preserve_index=False)
                if writer is None:
                    writer = pq.ParquetWriter(staged, table.schema, compression="zstd")
                writer.write_table(table)
                scale_rows.append(
                    {
                        "eligible": int(good.sum()),
                        "covered": int((good & (code > 0)).sum()),
                        "near_intervals": int(
                            (
                                good
                                & (code > 0)
                                & frame.within_1km_preceding_2h.fillna(0).gt(0).to_numpy()
                            ).sum()
                        ),
                    }
                )
                focal = e[e.site_code.eq(s)]
                for radius, sel, near in [
                    ("near", focal.distance_m.le(1000), local_times),
                    ("far", focal.distance_m.gt(3000) & focal.distance_m.le(5000), all_times),
                ]:
                    for comparison in compare(
                        focal[sel], near, raw, pred, good, norm, grid, weather[s], periods
                    ):
                        comparison["radius"] = radius
                        comparisons.append(comparison)
        finally:
            if writer is not None:
                writer.close()
        staged.replace(join_path)
    rows = pd.concat(comparisons, ignore_index=True)
    primary = rows[
        (rows.radius == "near") & (rows.matching == "calendar") & (rows.release_status == "final")
    ]
    register = pd.read_parquet(
        DATA_DIR / "geo/sites_geo.parquet", columns=["site_code", "site_use_type"]
    )
    acute = register.loc[register.site_use_type.eq("General acute hospital"), "site_code"]
    specs = {
        "within_1km_final": primary,
        "within_500m_final": primary[primary.distance_m <= 500],
        "serious_fatal_within_1km_final": primary[primary.severity_code.isin([1, 2])],
        "slight_within_1km_final": primary[primary.severity_code.eq(3)],
        "general_acute_sites_within_1km_final": primary[primary.site_code.isin(acute)],
        "within_1km_weather_matched_final": rows[
            (rows.radius == "near")
            & (rows.matching == "weather")
            & (rows.release_status == "final")
        ],
        "ring_3_to_5km_final": rows[
            (rows.radius == "far")
            & (rows.matching == "calendar")
            & (rows.release_status == "final")
        ],
        "within_1km_provisional": rows[
            (rows.radius == "near")
            & (rows.matching == "calendar")
            & (rows.release_status == "provisional")
        ],
    }
    exposure = pd.DataFrame(scale_rows).sum()
    result = {
        "sources": [
            {
                k: r.get(k)
                for k in (
                    "year",
                    "period_start",
                    "period_end",
                    "availability",
                    "release_date",
                    "url",
                )
            }
            for r in manifest["sources"]
        ],
        "attribution": manifest["attribution"],
        "panel": {
            "path": str(join_path.relative_to(DATA_DIR.parent.parent))
            if join_path.is_relative_to(DATA_DIR.parent.parent)
            else str(join_path),
            "key": ["site_code", "target_utc"],
            "rows": len(grid) * len(sites),
            "sites": len(sites),
            "first_target_utc": prediction.index.min().isoformat(),
            "last_target_utc": prediction.index.max().isoformat(),
            "benchmark_eligible_regular_half_hours": int(exposure.eligible),
            "collision_covered_eligible_half_hours": int(exposure.covered),
            "covered_eligible_half_hours_with_exposure_within_1km_preceding_2h": int(
                exposure.near_intervals
            ),
            "counts": "All geocoded, interpretable-time reported injury collisions within the indicated British National Grid distance, even if another study site is closer. Interval counts use [target, target+30min); preceding counts use (target−2h, target]. Nullable outside downloaded periods; zeros mean no matching recorded event. Unreported, ungeocoded and ambiguously timed events cannot be counted.",
        },
        "estimand": "Mean event-minus-control difference, each matched collision weighted equally. Absolute half-hour error and signed residual (actual minus forecast) are percentages of the fixed site mean observed import across all benchmark-eligible, regular half-hours in the final collision years. Peak error compares forecast and observed maximum over the four fully post-event intervals on the same scale.",
        "design": f"Stored day-ahead {forecast_label} forecasts at 91 sites, benchmark complete-day/coverage filter, ordinary 48-slot local days. Each case is assigned only to the nearest forecast site. No other collision within the exposure band's outer radius in ±4 h. Post uses the next four fully post-occurrence half-hours; pre uses the last four fully pre-occurrence intervals. The straddling interval is omitted when the event is between slots. Each control has the same site, local weekday and clock minute, calendar month and year, bank-holiday status and no local collision within ±4 h. At least two distinct controls required. Weather sensitivity also matches wet/dry (1 mm) and daily mean temperature within 4°C.",
        "uncertainty": "95% percentile intervals from 2,000 synchronized circular 28-calendar-day block resamples of event-date contributions, seed 20261126; schedules, sites, matches and published occurrences held fixed. Pre and change contrasts check for differences already present before occurrence. Far-ring cases/controls exclude other reports within 5 km and may have a different site mix.",
        "availability": "Recorded occurrence timestamps are known retrospectively. They do not encode reporting latency, travel disruption duration, hospital destination or hospital activity. Each source release postdates its events. Incident occurrence on forecast target days was unavailable at D−1 16:30. No operational incident regressor was tested.",
        "quality": "Great Britain police-reported personal-injury collisions. National release coverage does not imply complete reporting in every locality, particularly Staffordshire in 2023. Retrospective associations can reflect local activity, weather, site mix and reporting. Benchmark predictions were backtested, not contemporaneously issued.",
        "diagnostics": {
            "geocoded_unambiguous_collision_rows": len(events),
            "nearest_site_within_1km_in_source": int((nearest_dist <= 1000).sum()),
            "ambiguous_nearest_forecast_site_within_1km": int(
                ((nearest_dist <= 1000) & tied_site).sum()
            ),
            "tied_nearest_site_rule": "Exclude ambiguous nearest-site assignments from event averaging; interval joins count all reports within each site's radius.",
        },
        "results": {k: summarize(v) for k, v in specs.items()},
    }
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--collision-dir", type=Path, default=DATA_DIR / "external/dft/stats19")
    parser.add_argument(
        "--join", type=Path, default=DATA_DIR / "interim/traffic_collision_forecast_panel.parquet"
    )
    parser.add_argument(
        "--report", type=Path, default=REPORTS_DIR / "traffic_forecasts/collision_associations.json"
    )
    args = parser.parse_args()
    main(args.collision_dir, args.join, args.report)
