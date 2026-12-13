"""Replay hourly electricity forecast corrections on local DfT manual survey days.

Run with the project Python environment. The matched site-hour parquet stays
in the ignored interim data directory; the report contains aggregate results.
"""

import argparse
import hashlib
import json
import shutil
import urllib.request
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
import pandas as pd
from meter_replay import original_readings
from scipy.spatial import cKDTree
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from sense_energy.config import DATA_DIR, EXTERNAL_DIR, LOCAL_TZ, REPORTS_DIR

TRAFFIC = EXTERNAL_DIR / "sense_del/sense_del/traffic"
YEARS = [2015, 2016, 2017, 2018, 2019, 2023, 2024]
OFFICIAL_URL = "https://storage.googleapis.com/dft-statistics/road-traffic/downloads/data-gov-uk/dft_traffic_counts_raw_counts.zip?generation=1780520137485304"
OFFICIAL_SHA256 = "8b5ff900af18a0dd3cbabdc64c8e78fe1d3a042c933102c4973d79bc46b1a9db"
DAY_SITE = ["day", "site_code"]
MODELS = [
    "chronos_ifs",
    "traffic_only_update",
    "calendar",
    "history",
    "remote_oracle",
    "local_oracle",
    "remote_and_local",
]


def official_2025(path, columns):
    """Fetch the specific DfT bulk release when absent; retain only its 2025 records."""
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        with NamedTemporaryFile(dir=path.parent, delete=False) as temp:
            filename = Path(temp.name)
            try:
                with urllib.request.urlopen(OFFICIAL_URL, timeout=120) as response:
                    shutil.copyfileobj(response, temp)
                temp.flush()
                with filename.open("rb") as f:
                    if hashlib.file_digest(f, "sha256").hexdigest() != OFFICIAL_SHA256:
                        raise ValueError("Downloaded DfT release failed SHA-256 verification")
                filename.replace(path)
            finally:
                filename.unlink(missing_ok=True)
    with path.open("rb") as f:
        if hashlib.file_digest(f, "sha256").hexdigest() != OFFICIAL_SHA256:
            raise ValueError("Expected DfT raw count release covering 2000–2025")
    parts = []
    for chunk in pd.read_csv(path, usecols=columns, chunksize=150_000):
        part = chunk[chunk.year.eq(2025)]
        if len(part):
            parts.append(part)
    return pd.concat(parts, ignore_index=True)


def road_surveys(archive):
    columns = {
        "count_point_id": "point",
        "count_date": "day",
        "direction_of_travel": "direction",
        "all_motor_vehicles": "flow",
        "hour": "hour",
        "year": "year",
        "easting": "east",
        "northing": "north",
    }
    raw = pd.read_parquet(
        next(TRAFFIC.glob("*raw_counts.parquet")),
        columns=list(columns),
        filters=[("year", "in", YEARS)],
    )
    raw = pd.concat([raw, official_2025(archive, list(columns))], ignore_index=True).rename(
        columns=columns
    )
    raw["day"] = pd.to_datetime(raw.day)
    for c in ["flow", "hour", "east", "north", "point"]:
        raw[c] = pd.to_numeric(raw[c])
    if raw.duplicated(["point", "day", "direction", "hour"]).any():
        raise ValueError("Nonunique direction/hour in a road survey")
    if set(raw.hour.unique()) != set(range(7, 19)) or raw.flow.lt(0).any():
        raise ValueError("Unexpected DfT survey hour or flow")
    # A complete paired-direction station-hour makes a comparable two-way volume.
    hour = raw.groupby(["day", "point", "hour"], as_index=False).agg(
        flow=("flow", "sum"),
        observations=("flow", "count"),
        directions=("direction", "nunique"),
        east=("east", "first"),
        north=("north", "first"),
    )
    hour = hour[hour.observations.eq(2) & hour.directions.eq(2)]
    hour = hour[hour.groupby(["day", "point"]).hour.transform("size").eq(12)].copy()
    historical = hour[hour.day.dt.year.le(2019)].groupby(["point", "hour"]).flow.median()
    survey = hour[hour.day.dt.year.ge(2023)].join(
        historical.rename("prior_flow"), on=["point", "hour"]
    )
    aadf = (
        pd.read_parquet(
            next(TRAFFIC.glob("*counts_aadf.parquet")),
            columns=["count_point_id", "year", "all_motor_vehicles"],
            filters=[("year", ">=", YEARS[0]), ("year", "<=", 2019)],
        )
        .sort_values("year")
        .drop_duplicates("count_point_id", keep="last")
        .set_index("count_point_id")
    )
    survey = survey.join(aadf.all_motor_vehicles.rename("prior_aadf"), on="point")
    survey = survey.dropna(subset=["prior_flow", "prior_aadf", "east", "north"]).copy()
    survey["log_deviation"] = np.log1p(survey.flow) - np.log1p(survey.prior_flow)
    audit = {
        str(y): dict(
            raw_direction_hours=len(g),
            raw_count_points=g.point.nunique(),
            raw_survey_dates=g.day.nunique(),
            raw_point_days=g[["day", "point"]].drop_duplicates().shape[0],
        )
        for y, g in raw[raw.year.ge(2023)].groupby("year")
    }
    return survey, audit


def match_counters(surveys, sites):
    """Select the nearest surveyed eligible point on each date, then a remote control."""
    rows = []
    for _, group in surveys.groupby("day"):
        stations = group.drop_duplicates("point").set_index("point")
        xy = stations[["east", "north"]].to_numpy()
        origins = sites[["eastings", "northings"]].to_numpy()
        distance, offset = cKDTree(xy).query(origins, distance_upper_bound=2000)
        by_hour = group.pivot(index="point", columns="hour", values="log_deviation").reindex(
            stations.index
        )
        for i in np.flatnonzero(np.isfinite(distance)):
            remote = np.linalg.norm(xy - origins[i], axis=1) > 10000
            if remote.sum() < 5:
                continue
            point = stations.index[offset[i]]
            control = by_hour.iloc[remote].median().rename("remote_log_deviation")
            site = group[group.point.eq(point)].join(control, on="hour")
            rows.append(
                site.assign(
                    site_code=sites.index[i],
                    distance_m=distance[i],
                    remote_points=int(remote.sum()),
                )
            )
    joined = pd.concat(rows, ignore_index=True)
    return joined.drop(columns=["east", "north", "observations", "directions"])


def attach_forecasts(links):
    """Compare both half-hours with original readings from every contributing meter."""
    cols = sorted(links.site_code.unique())
    raw = pd.read_parquet(DATA_DIR / "processed/elec/site/wide_raw.parquet", columns=cols)
    strict, *_ = original_readings(DATA_DIR, raw)
    actual = pd.DataFrame(strict, index=raw.index, columns=cols)
    actual = actual.where(actual.gt(0))
    # Use a pre-issue daytime level to pool residuals across differently sized sites.
    local = actual.index.tz_convert(LOCAL_TZ).tz_localize(None)
    filt = (local.hour >= 7) & (local.hour < 19)
    daytime = actual[filt].groupby(local[filt].normalize())
    daily = (2 * daytime.mean()).where(daytime.count().eq(24))
    scale = daily.rolling(28, min_periods=14).mean().shift(2)
    links = links.join(
        scale.rename_axis(index="day", columns="site_code").stack().rename("scale"), on=DAY_SITE
    )
    forecasts = pd.read_parquet(
        REPORTS_DIR / "forecast_anatomy/forecasts_record_ifs.parquet",
        columns=["site_code", "target", "point"],
        filters=[("site_code", "in", cols), ("target", "<", pd.Timestamp("2026-01-01", tz="UTC"))],
    ).set_index(["target", "site_code"])["point"]
    if forecasts.index.has_duplicates:
        raise ValueError("Duplicate stored forecast")
    kwh, predicted = [], []
    idx = actual.columns.get_indexer(links.site_code)
    local_hour = links.day + pd.to_timedelta(links.hour, unit="h")
    for minute in [0, 30]:
        target = (
            (local_hour + pd.to_timedelta(minute, unit="min"))
            .dt.tz_localize(LOCAL_TZ)
            .dt.tz_convert("UTC")
        )
        time_idx = actual.index.get_indexer(target)
        if np.any(time_idx < 0):
            raise ValueError("Survey timestamp outside electricity grid")
        kwh.append(actual.to_numpy()[time_idx, idx])
        predicted.append(
            forecasts.reindex(pd.MultiIndex.from_arrays([target, links.site_code])).to_numpy()
        )
    links = links.assign(actual_kwh=kwh[0] + kwh[1], forecast_kwh=predicted[0] + predicted[1])
    available = links.dropna(subset=["scale", "forecast_kwh", "actual_kwh"])
    return available[available.groupby(DAY_SITE).hour.transform("count").eq(12)].copy()


def counts(x):
    cases = x.drop_duplicates(DAY_SITE)
    return dict(
        site_days=len(cases),
        sites=cases.site_code.nunique(),
        dates=cases.day.nunique(),
        hours=len(x),
        points=cases.point.nunique(),
        median_distance_m=float(cases.distance_m.median()),
        first_day=cases.day.min().date().isoformat(),
        last_day=cases.day.max().date().isoformat(),
    )


def evaluate(x, year, reference="chronos_ifs"):
    methods = [reference if m == "chronos_ifs" else m for m in MODELS]
    train, test = x.day.dt.year.lt(year), x.day.dt.year.eq(year)
    controls = pd.DataFrame(
        {
            "prediction": x.forecast_kwh / x.scale,
            "clock_sin": np.sin(2 * np.pi * x.hour / 24),
            "clock_cos": np.cos(2 * np.pi * x.hour / 24),
            "year_sin": np.sin(2 * np.pi * x.day.dt.dayofyear / 365.25),
            "year_cos": np.cos(2 * np.pi * x.day.dt.dayofyear / 365.25),
        },
        index=x.index,
    )
    controls = pd.concat(
        [controls, pd.get_dummies(x.day.dt.weekday, prefix="weekday", dtype=float)], axis=1
    )
    history = controls.assign(road_hour=np.log1p(x.prior_flow), road_annual=np.log1p(x.prior_aadf))
    remote = history.assign(remote=x.remote_log_deviation)
    features = {
        "calendar": controls,
        "history": history,
        "remote_oracle": remote,
        "local_oracle": history.assign(local=x.log_deviation),
        "remote_and_local": remote.assign(
            local_minus_remote=x.log_deviation - x.remote_log_deviation
        ),
    }
    y = (x.actual_kwh - x.forecast_kwh) / x.scale
    target = x.loc[test, [*DAY_SITE, "point", "actual_kwh", "forecast_kwh"]].copy()
    target[reference] = abs(target.forecast_kwh - target.actual_kwh)
    # A single, zero-intercept adjustment isolates the observed local road
    # deviation while returning the original forecast at its historical norm.
    deviation = x.loc[train, "log_deviation"].to_numpy()
    slope = (deviation @ y[train].to_numpy()) / (deviation @ deviation)
    traffic_update = (
        target.forecast_kwh + x.loc[test, "scale"] * slope * x.loc[test, "log_deviation"]
    )
    target["traffic_only_update"] = abs(traffic_update - target.actual_kwh)
    for name, values in features.items():
        model = make_pipeline(StandardScaler(), Ridge(alpha=20))
        model.fit(values.loc[train], y[train])
        forecast = (
            target.forecast_kwh + x.loc[test, "scale"] * model.predict(values.loc[test])
        ).clip(lower=0)
        target[name] = abs(forecast - target.actual_kwh)
    summed = target.groupby(DAY_SITE)[["actual_kwh", *methods]].sum()
    err = 100 * summed[methods].div(summed.actual_kwh, axis="index")
    # The same calendar blocks carry all simultaneous sites and policies. Normalise
    # by the sampled site-days, so a sparse calendar cannot drop an estimator's unit.
    days = pd.date_range(
        err.index.get_level_values("day").min(), err.index.get_level_values("day").max()
    )
    total = err.groupby("day").sum().reindex(days, fill_value=0)
    numbers = err.groupby("day").size().reindex(days, fill_value=0).to_numpy()
    rng = np.random.default_rng(20261126)
    starts = rng.integers(len(days), size=(2000, (len(days) + 13) // 14))
    sampled = ((starts[:, :, None] + np.arange(14)) % len(days)).reshape(2000, -1)[:, : len(days)]
    boot = total.to_numpy()[sampled].sum(axis=1) / numbers[sampled].sum(axis=1)[:, None]
    contrasts = {}
    for a, b in [
        ("traffic_only_update", reference),
        ("calendar", reference),
        ("history", "calendar"),
        ("local_oracle", "history"),
        ("remote_oracle", "history"),
        ("local_oracle", "remote_oracle"),
        ("remote_and_local", "remote_oracle"),
    ]:
        delta = err[a] - err[b]
        contrasts[f"{a}_minus_{b}"] = {
            "pp": float(delta.mean()),
            "paired_date_block_95_pp": np.quantile(
                boot[:, methods.index(a)] - boot[:, methods.index(b)], [0.025, 0.975]
            ).tolist(),
        }
    return {
        ("fit_2023" if year == 2024 else "fit_2023_and_2024"): counts(x[train]),
        f"test_{year}": counts(x[test]),
        "traffic_only_update_slope": float(slope),
        "heldout_log_traffic_deviation_quartiles": x.loc[test, "log_deviation"]
        .quantile([0.25, 0.5, 0.75])
        .tolist(),
        "test_sites_also_in_fit": len(
            set(x.loc[test, "site_code"]) & set(x.loc[train, "site_code"])
        ),
        "equal_site_day_nmae_pct": err.mean().to_dict(),
        "equal_site_sensitivity_pct": err.groupby("site_code").mean().mean().to_dict(),
        "contrasts": contrasts,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--join", type=Path, default=DATA_DIR / "interim/traffic_count_forecast_hours.parquet"
    )
    parser.add_argument(
        "--output", type=Path, default=REPORTS_DIR / "traffic_forecasts/dft_count_surveys.json"
    )
    parser.add_argument(
        "--official-archive",
        type=Path,
        default=EXTERNAL_DIR / "dft/manual_counts/road_counts_2000_2025.zip",
    )
    args = parser.parse_args()
    survey, audit = road_surveys(args.official_archive)
    roster = pd.read_csv(REPORTS_DIR / "poc/scores_per_site.csv", usecols=["model", "site_code"])
    sites = pd.read_parquet(DATA_DIR / "geo/sites_geo.parquet").set_index("site_code")
    sites = sites.loc[sites.index.isin(roster[roster.model.eq("seasonal_naive")].site_code)].dropna(
        subset=["eastings", "northings"]
    )
    links = match_counters(survey, sites)
    results = attach_forecasts(links).sort_values([*DAY_SITE, "hour"])
    args.join.parent.mkdir(parents=True, exist_ok=True)
    results.to_parquet(args.join, index=False)
    coverage = {}
    scores = {}
    later = {}
    for radius in (1000, 2000):
        group = links[links.distance_m.le(radius)]
        coverage[str(radius)] = {
            str(int(y)): counts(xx) for y, xx in group.groupby(group.day.dt.year)
        }
        matched = results[results.distance_m.le(radius)]
        scores[str(radius)] = evaluate(matched, 2024)
        later[str(radius)] = evaluate(matched, 2025)
    out = {
        "source": "Department for Transport road traffic statistics. SENSE bundle through 2024; 2025 raw records from the DfT bulk release. Contains public sector information licensed under Open Government Licence v3.0.",
        "official_2025_dataset": dict(
            url=OFFICIAL_URL,
            sha256=OFFICIAL_SHA256,
            download_page="https://roadtraffic.dft.gov.uk/downloads",
        ),
        "official_definitions": "https://roadtraffic.dft.gov.uk/about",
        "matched_sample_limits": "Manual surveys sample selected weekdays and hours. In this extract each point was visited on only one date per year. All matched site-days fall in March–July or September–October. Earlier energy models and annual traffic files are retrospective archives; original publication/revision timestamps are not verified.",
        "design": "Fit on 2023 to test 2024, then fit on 2023–24 to test 2025. Complete 07:00–19:00 survey/forecast days. Match to closest qualifying point within 1 km; 2 km sensitivity. Distance is Euclidean in British National Grid from the registered site postcode. Two directions, all twelve hours, a historical baseline and at least five remote points are required. Road counts do not measure hospital attendance.",
        "road_features": "Prior hourly motor volume is the 2015–19 median two-direction total at the same count point and local hour. AADF is its latest 2015–19 estimated annual average daily flow. Same-day deviation is log(1+count) less log(1+prior hourly volume). Remote control is the median deviation at surveyed points more than 10 km from the site at the same time. The historic-volume comparison conditions on the measured road/survey schedule.",
        "energy": "Day-ahead Chronos-2 + IFS electricity forecast at 16:30 local D−1. Sum both original half-hour meter observations and predictions per hour. Require all 24 half-hours and at least 14 fully observed daytime means in the preceding 28 days through D−2. Linear pooled ridge residual corrections (alpha 20) use the prior daytime scale, forecast, clock, weekday and seasonal harmonics. As a direct sensitivity, fit one zero-intercept least-squares slope of scaled residual on local log traffic deviation. Standardisation and coefficients use earlier calendar years only. Current road counts and remote counts are retrospective tests.",
        "score": "For each site and survey day, sum absolute hourly prediction errors and divide by 12-hour measured demand; average equally across site-days. Negative paired differences mean improved error. Uncertainty conditional on the fitted model uses 2,000 synchronized circular 14-calendar-day blocks in each holdout year.",
        "forecast_panel_sites": len(sites),
        "raw_audit": audit,
        "road_matched_before_meter_filter": coverage,
        "by_radius_metres": scores,
        "holdout_2025_by_radius_metres": later,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(out, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
