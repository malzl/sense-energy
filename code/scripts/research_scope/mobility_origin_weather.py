"""Incremental association of 2024 origin-weighted weather with footfall and grid import.

This retrospective screening analysis uses final annual visit weights and observed ERA5.
All comparisons score matched days in forward monthly folds. Only aggregate results are saved.
"""

import argparse
import json
from pathlib import Path

import holidays
import numpy as np
import pandas as pd
import xarray as xr
from mobility_origin_profiles import load_origin_visits
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from sense_energy.config import EXTERNAL_DIR, LOCAL_TZ, PROJECT_ROOT, REPORTS_DIR
from sense_energy.data.mobility import ATTRIBUTION, load_visits
from sense_energy.experiments.trust_transfer_data import load_transfer_panel


def exposure_weights(origins, centroids, lat, lon):
    """Nearest ERA5 cell, conditional on a centroid actually inside the archived domain."""
    located = origins.merge(
        centroids, left_on="LSOA of origin", right_on="lsoa_code", validate="many_to_one"
    )
    located = located.loc[
        located.latitude.between(min(lat), max(lat)) & located.longitude.between(min(lon), max(lon))
    ].copy()
    iy = np.abs(located.latitude.to_numpy()[:, None] - lat).argmin(axis=1)
    ix = np.abs(located.longitude.to_numpy()[:, None] - lon).argmin(axis=1)
    located["cell"] = iy * len(lon) + ix
    masses = located.pivot_table(index="cell", columns="id", values="visits", aggfunc="sum")
    masses = masses.reindex(range(len(lat) * len(lon))).fillna(0)
    named = origins.loc[origins["LSOA of origin"] != "other"].groupby("id").visits.sum()
    total = origins.groupby("id").visits.sum()
    support = pd.DataFrame(
        {
            "all_mass_pct": 100 * masses.sum() / total,
            "named_mass_pct": 100 * masses.sum() / named,
            "cells": masses.gt(0).sum(),
        }
    )
    return masses.div(masses.sum()), support


def weather_features(origins, centroids, sites):
    path = EXTERNAL_DIR / "weather" / "era5" / "reanalysis"
    with xr.open_dataset(path / "2024-01.nc") as sample:
        lat, lon = sample.latitude.to_numpy(), sample.longitude.to_numpy()
    weights, support = exposure_weights(origins, centroids, lat, lon)
    ids = weights.columns
    # All three registered hospital locations fall in one cell. The campus comparator
    # uses that same Exeter reference weather, without assigning it an inferred location.
    hospitals = sites.set_index("site_code").loc[ids[ids != "university"]]
    if hospitals[["latitude", "longitude"]].isna().any().any():
        raise ValueError("Missing registered hospital coordinate")
    site_y = np.abs(hospitals.latitude.to_numpy()[:, None] - lat).argmin(axis=1)
    site_x = np.abs(hospitals.longitude.to_numpy()[:, None] - lon).argmin(axis=1)
    local_cells = np.unique(site_y * len(lon) + site_x)
    if len(local_cells) != 1:
        raise ValueError("Different hospital weather cells. Use separate local references.")
    local_cell = local_cells[0]
    # The regional control averages distinct supplied profiles, so an exact duplicate
    # counts once. The alternative and focal models then each have two extra covariates.
    shared_weights = weights.T.drop_duplicates().mean().to_numpy()
    chunks = {var: [] for var in ("t2m", "tp", "ssrd")}
    for month in pd.date_range("2024-01-01", "2025-01-01", freq="MS"):
        with xr.open_dataset(path / f"{month:%Y-%m}.nc") as ds:
            if month.year == 2025:
                ds = ds.isel(valid_time=slice(0, 1))
            np.testing.assert_array_equal(ds.latitude, lat)
            np.testing.assert_array_equal(ds.longitude, lon)
            idx = pd.DatetimeIndex(ds.valid_time.to_numpy()).tz_localize("UTC")
            for var, pieces in chunks.items():
                # Accumulations end at valid_time. Midnight belongs to the preceding day.
                stamp = idx if var == "t2m" else idx - pd.DateOffset(minutes=1)
                day = stamp.tz_convert(LOCAL_TZ).tz_localize(None).normalize()
                readings = {}
                grid = (
                    ds[var]
                    .transpose("valid_time", "latitude", "longitude")
                    .to_numpy()
                    .reshape(len(idx), -1)
                )
                if not np.isfinite(grid).all():
                    raise ValueError("Missing ERA5 weather on the archived grid")
                if var == "t2m":
                    grid = grid - 273.15
                elif var == "tp":
                    grid = np.maximum(grid, 0) * 1000
                else:
                    grid = grid / 3.6e6
                readings[f"local_{var}"] = grid[:, local_cell]
                if var != "ssrd":
                    readings[f"shared_{var}"] = grid @ shared_weights
                    for dest, vals in zip(ids, (grid @ weights.to_numpy()).T, strict=True):
                        readings[f"{dest}_{var}"] = vals
                pieces.append(pd.DataFrame(readings, index=day).loc[day.year == 2024])
    midnight = pd.date_range("2024-01-01", "2025-01-01", freq="D", tz=LOCAL_TZ)
    day_lengths = (midnight[1:] - midnight[:-1]).total_seconds() / 3600
    daily_parts = []
    for var, pieces in chunks.items():
        grouped = pd.concat(pieces).groupby(level=0)
        np.testing.assert_array_equal(grouped.size().index, midnight[:-1].tz_localize(None))
        np.testing.assert_array_equal(grouped.size(), day_lengths)
        daily_parts.append(grouped.mean() if var == "t2m" else grouped.sum())
    daily = pd.concat(daily_parts, axis=1)
    daily.index.name = "date"
    return daily, support


def measured_outcomes(index, destinations):
    visits = load_visits()
    visits = visits.pivot(index="date", columns="id", values="visits")
    visits.index = pd.to_datetime(visits.index)
    series = {"visits": visits.reindex(index=index, columns=destinations)}
    panel = load_transfer_panel()
    locations = destinations.drop("university")
    kw = panel.actual[locations] * 2
    local = kw.index.tz_convert(LOCAL_TZ)
    kw = kw.loc[local.year == 2024]
    local = kw.index.tz_convert(LOCAL_TZ)
    civil = local.tz_localize(None).normalize()
    for label, use in [
        ("daily_mean_kw", np.ones(len(kw), dtype=bool)),
        ("daytime_mean_kw", (local.hour >= 8) & (local.hour < 18)),
    ]:
        groups = kw[use].groupby(civil[use])
        series[label] = (
            groups.mean().where(groups.count().eq(groups.size(), axis="index")).reindex(index)
        )
    return series


def make_features(target, weather, dest):
    day = target.index
    holidays_ew = holidays.UK(subdiv="ENG", years=[2024])
    phase = 2 * np.pi * (day.dayofyear - 1) / 365.25
    base = pd.DataFrame(
        {f"weekday_{i}": (day.dayofweek == i).astype(float) for i in range(7)}, index=day
    )
    base["annual_sin"], base["annual_cos"] = np.sin(phase), np.cos(phase)
    base["holiday"] = [float(d.date() in holidays_ew) for d in day]
    base["christmas"] = ((day.month == 12) & (day.day >= 24)).astype(float)
    base["lag2"], base["lag7"] = target.shift(2), target.shift(7)
    base["recent_week"] = target.shift(2).rolling(7, min_periods=4).mean()
    t = weather.local_t2m
    base["temperature"], base["cool_degree"], base["heat_degree"] = (
        t,
        (t - 18).clip(lower=0),
        (14 - t).clip(lower=0),
    )
    base["rain"], base["solar"] = np.log1p(weather.local_tp), weather.local_ssrd
    covariates = {"local": base}
    for name, prefix in [("own", dest), ("regional", "shared")]:
        covariates[name] = base.assign(
            temperature_contrast=weather[f"{prefix}_t2m"] - t,
            rain_contrast=np.log1p(weather[f"{prefix}_tp"]) - base.rain,
        )
    return covariates


def expanding_errors(target, inputs):
    first_months = pd.date_range("2024-05-01", "2024-12-01", freq="MS")
    pred = pd.DataFrame(index=target.index, columns=inputs, dtype=float)
    usable = (
        target.notna() & inputs["own"].notna().all(axis=1) & inputs["regional"].notna().all(axis=1)
    )
    for start in first_months:
        train = usable & (target.index < start - pd.DateOffset(days=1))
        test = usable & (target.index >= start) & (target.index < start + pd.offsets.MonthBegin())
        if train.sum() < 35 or not test.any():
            continue
        for name, x in inputs.items():
            model = make_pipeline(StandardScaler(), Ridge(alpha=10))
            model.fit(x.loc[train], target[train])
            pred.loc[test, name] = model.predict(x.loc[test]).clip(0)
    return pred.dropna().join(target.rename("actual"))


def compare(scored):
    """Paired calendar-block bootstrap for the equal-destination normalised MAE differences."""
    idx = pd.date_range("2024-05-01", "2024-12-31")
    if any(len(f) == 0 for f in scored.values()):
        raise ValueError("Insufficient evaluation dates at one or more destinations")
    directions = ("local", "regional", "own")
    actual = np.column_stack([f.actual.reindex(idx).fillna(0) for f in scored.values()])
    error = np.stack(
        [
            np.column_stack(
                [(f[model] - f.actual).abs().reindex(idx).fillna(0) for f in scored.values()]
            )
            for model in directions
        ]
    )
    by_site = 100 * error.sum(axis=1) / actual.sum(axis=0)
    rng = np.random.default_rng(20261126)
    starts = rng.integers(len(idx), size=(2000, (len(idx) + 13) // 14))
    draws = ((starts[:, :, None] + np.arange(14)) % len(idx)).reshape(2000, -1)[:, : len(idx)]
    denom = actual[draws].sum(axis=1)
    if (denom <= 0).any():
        raise ValueError("A bootstrap draw lost a destination")
    comparisons = {}
    for ref in ("local", "regional"):
        j = directions.index(ref)
        paired = (100 * (error[2] - error[j])[draws].sum(axis=1) / denom).mean(axis=1)
        comparisons[f"own_minus_{ref}_pp"] = dict(
            estimate=float((by_site[2] - by_site[j]).mean()),
            ci95=np.quantile(paired, [0.025, 0.975]).tolist(),
        )
    return dict(
        nmae_pct=dict(zip(directions, by_site.mean(axis=1).tolist(), strict=True)),
        per_destination={
            s: dict(days=len(f), **dict(zip(directions, by_site[:, j].tolist(), strict=True)))
            for j, (s, f) in enumerate(scored.items())
        },
        **comparisons,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, default=PROJECT_ROOT / "mobility2.zip")
    parser.add_argument(
        "--centroids",
        type=Path,
        default=EXTERNAL_DIR / "ons/lsoa11_ew_population_weighted_centroids.csv",
    )
    parser.add_argument("--output", type=Path, default=REPORTS_DIR / "mobility2" / "weather.json")
    args = parser.parse_args()
    origins = load_origin_visits(args.archive)
    locations = pd.read_csv(args.centroids)
    sites = pd.read_parquet(PROJECT_ROOT / "code/data/geo/sites_geo.parquet")
    weather, support = weather_features(origins, locations, sites)
    outcomes = measured_outcomes(weather.index, support.index)
    diagnostics = {}
    for dest in support.index:
        diagnostics[dest] = {
            var: dict(
                local_correlation=float(weather[f"{dest}_{var}"].corr(weather[f"local_{var}"])),
                mean_absolute_difference=float(
                    (weather[f"{dest}_{var}"] - weather[f"local_{var}"]).abs().mean()
                ),
            )
            for var in ("t2m", "tp")
        }
    scores = {}
    for outcome, values in outcomes.items():
        scored = {
            dest: expanding_errors(values[dest], make_features(values[dest], weather, dest))
            for dest in values.columns
        }
        scores[outcome] = compare(scored)
    result = dict(
        attribution=ATTRIBUTION,
        weather_source="Contains modified Copernicus Climate Change Service information (2024).",
        geography=args.centroids.name,
        interpretation="Retrospective association using final 2024 visit shares and observed ERA5 weather.",
        method=(
            "Expanding monthly folds May–December 2024, with training targets through two days "
            "before each fold. Separate standardized ridge models per destination, alpha 10. "
            "The local model uses calendar, lagged target and Exeter weather. The other models "
            "add temperature and log-rain contrasts against Exeter, either for each destination "
            "or averaged equally across distinct reported weather profiles."
        ),
        outcomes=(
            "Daily visits at four destinations, and mean grid import in kW across complete "
            "local civil days or complete 08:00–18:00 periods at the three metered hospitals. "
            "Supply roster fixed in December 2024."
        ),
        score=(
            "Absolute error divided by summed measured outcome by destination, averaged equally. "
            "Paired percentile intervals use 2,000 synchronised circular 14-day calendar blocks."
        ),
        support=support.to_dict(orient="index"),
        weather_diagnostics=diagnostics,
        tests=scores,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
