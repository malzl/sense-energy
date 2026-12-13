"""Test frozen 2024 origin weights against site weather in 2025–26 day-ahead import forecasts.

Run locally with the project interpreter. Inputs include the licensed origin ZIP and the
2011 ONS population-weighted centroids. Only aggregate diagnostics and scores are written.
"""

import argparse
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd
from scipy.integrate import trapezoid
from sklearn.linear_model import Ridge
from sklearn.neighbors import BallTree
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from sense_energy.config import DATA_DIR, LOCAL_TZ, REPORTS_DIR
from sense_energy.data.mobility import ATTRIBUTION
from sense_energy.experiments.features import _holiday_set
from sense_energy.experiments.trust_transfer_data import load_transfer_panel

SITES = ["RH801", "RH802", "RH8K6"]
DATES = pd.date_range("2024-03-01", "2026-05-08", freq="D")
TEST_START = pd.Timestamp("2025-01-02")
STEPS = np.array([18, 24, 30, 36, 42, 48])
RADIUS_KM = 30
EARTH_KM = 6371.0088
ALPHA = 10
BOOTSTRAPS = 2000
BLOCK = 14
SEED = 20261126
FORECAST_SOURCE = {
    "credit": "Contains ECMWF open data. IFS ensemble control forecasts (CC BY 4.0), from local NHS-site extracts of the ECMWF Open Data AWS mirror.",
    "url": "https://www.ecmwf.int/en/forecasts/datasets/open-data",
}


def spatial_weights(archive):
    with ZipFile(archive) as zipped:
        [member] = [name for name in zipped.namelist() if name.endswith(".csv")]
        with zipped.open(member) as file:
            origins = pd.read_csv(file).rename(columns={"LSOA of origin": "lsoa_code"})
    origins = origins.loc[origins.id.isin(SITES)]
    if origins.duplicated(["id", "lsoa_code"]).any() or origins.visits.le(0).any():
        raise ValueError("Expected unique campus/origin pairs with positive weights")
    # Audit exact duplicate delivered LSOA origin tables (e.g. RH802 == RH8K6 across all 860 LSOAs)
    piv_orig = origins.pivot(index="lsoa_code", columns="id", values="visits").fillna(0)
    duplicate_origin_pairs = [
        (a, b)
        for i, a in enumerate(piv_orig.columns)
        for b in piv_orig.columns[i + 1 :]
        if piv_orig[a].equals(piv_orig[b])
    ]
    places = pd.read_csv(DATA_DIR / "external/ons/lsoa11_ew_population_weighted_centroids.csv")
    origins_with_centres = origins.merge(places, on="lsoa_code", validate="many_to_one")
    sites = pd.read_parquet(
        DATA_DIR / "geo/sites_geo.parquet", columns=["site_code", "latitude", "longitude"]
    ).dropna()
    # These are the coordinates of the extracted IFS cells, including the archive crop.
    sites["latitude"] = (sites.latitude * 4).round().div(4).clip(50, 55)
    sites["longitude"] = (sites.longitude * 4).round().div(4).clip(-5, 2)
    cells = (
        sites.sort_values("site_code")
        .drop_duplicates(["latitude", "longitude"])
        .reset_index(drop=True)
    )
    coords = ["latitude", "longitude"]
    cell_by_site = (
        sites.merge(cells[coords].reset_index(names="cell"), on=coords).set_index("site_code").cell
    )
    tree = BallTree(np.radians(cells[coords]), metric="haversine")
    d, j = tree.query(np.radians(origins_with_centres[coords]))
    origins_with_centres["cell"] = j.ravel()
    origins_with_centres["distance_km"] = d.ravel() * EARTH_KM
    mapped = origins_with_centres.loc[origins_with_centres.distance_km.le(RADIUS_KM)]
    weights = {}
    diagnostics = {}
    for site in SITES:
        original = origins.loc[origins.id.eq(site)]
        supported = mapped.loc[mapped.id.eq(site)]
        grouped = (
            supported.groupby("cell").visits.agg(["size", "sum"]).reindex(cells.index, fill_value=0)
        )
        weights[site] = {
            "uniform": (grouped["size"] / grouped["size"].sum()).to_numpy(),
            "mobility": (grouped["sum"] / grouped["sum"].sum()).to_numpy(),
        }
        diagnostics[site] = {
            "supported_origins": len(supported),
            "forecast_cells": int(supported.cell.nunique()),
            "represented_share_total_visits": supported.visits.sum() / original.visits.sum(),
            "represented_share_named_visits": supported.visits.sum()
            / original.loc[original.lsoa_code.ne("other"), "visits"].sum(),
            "site_cell_share_of_represented_visits": weights[site]["mobility"][cell_by_site[site]],
            "duplicate_origin_table_with": [
                b if a == site else a for a, b in duplicate_origin_pairs if site in (a, b)
            ],
        }
    return cells, cell_by_site, weights, diagnostics


def daily_weather(cells):
    """Integrate linearly interpolated six-hourly forecasts over each London civil day."""
    folder = DATA_DIR / "external/weather/ifs_ens/sites"
    temp = pd.DataFrame(np.nan, index=DATES, columns=cells.index)
    rain = temp.copy()
    expected = pd.MultiIndex.from_product(
        [cells.site_code, STEPS], names=["site_code", "step_hours"]
    )
    runs = (DATES - pd.DateOffset(days=1)).tz_localize("UTC")
    starts = (DATES.tz_localize(LOCAL_TZ) - runs).total_seconds() / 3600
    stops = ((DATES + pd.DateOffset(days=1)).tz_localize(LOCAL_TZ) - runs).total_seconds() / 3600
    for day, run, start, stop in zip(DATES, runs, starts, stops, strict=True):
        file = folder / f"{run:%Y%m%d}T00z.parquet"
        if not file.exists():
            continue
        f = pd.read_parquet(
            file,
            columns=["site_code", "run_time", "grid", "step_hours", "t2m", "tp"],
            filters=[
                ("member", "=", 0),
                ("site_code", "in", cells.site_code.tolist()),
                ("step_hours", "in", STEPS),
            ],
        )
        if not f.grid.eq("0p25").all() or not f.run_time.eq(run).all():
            raise ValueError(f"Unexpected IFS grid or issue time in {file.name}")
        f = f.set_index(["site_code", "step_hours"]).reindex(expected)
        t = f.t2m.to_numpy(dtype=float).reshape(len(cells), -1) - 273.15
        p = f.tp.to_numpy(dtype=float).reshape(len(cells), -1) * 1000
        knots = np.r_[start, STEPS[(start < STEPS) & (stop > STEPS)], stop]
        # Each basis column interpolates one forecast lead to the civil-day integration knots.
        basis = np.stack([np.interp(knots, STEPS, col) for col in np.eye(len(STEPS))], axis=1)
        temp.loc[day] = t @ (trapezoid(basis, knots, axis=0) / (stop - start))
        rain.loc[day] = np.maximum(0, p @ (basis[-1] - basis[0]))
    return {"temperature": temp, "rain": rain}


def daily_import(half_hour_kwh=None):
    """Keep complete civil days across the fixed enrolment meter roster, in kWh."""
    if half_hour_kwh is None:
        half_hour_kwh = load_transfer_panel().actual
    values = half_hour_kwh[SITES].tz_convert(LOCAL_TZ)
    by_day = values.resample("D")
    index = by_day.size().index
    hours = (index + pd.DateOffset(days=1)).tz_convert("UTC") - index.tz_convert("UTC")
    counts = pd.Series(hours.total_seconds() / 1800, index=index)
    complete = by_day.sum().where(by_day.count().eq(counts, axis=0))
    return complete.tz_localize(None)


def designs(site, daily, weather, weights, site_cell):
    y = daily[site]
    x = pd.DataFrame(index=DATES)
    for lag in (2, 7, 14):
        x[f"load_lag_{lag}"] = y.shift(lag)
    x["load_week_mean"] = y.shift(2).rolling(7, min_periods=5).mean()
    for weekday in range(1, 7):
        x[f"weekday_{weekday}"] = (DATES.dayofweek == weekday).astype(float)
    phase = 2 * np.pi * DATES.dayofyear / 365.25
    x["season_sin"], x["season_cos"] = np.sin(phase), np.cos(phase)
    x["holiday"] = np.isin(
        DATES.to_numpy(dtype="datetime64[D]"), list(_holiday_set(range(2024, 2027)))
    )
    starts = DATES.tz_localize(LOCAL_TZ)
    x["hours"] = (
        (DATES + pd.DateOffset(days=1)).tz_localize(LOCAL_TZ) - starts
    ).total_seconds() / 3600
    groups = {"calendar_load": list(x.columns)}
    diagnostic = {}
    for channel, matrix in weather.items():
        local = matrix[site_cell]
        x[f"site_{channel}"] = local
        for label, w in weights.items():
            # Only positively weighted cells must be observed for this catchment.
            keep = w > 0
            x[f"{label}_{channel}"] = matrix.loc[:, keep] @ w[keep] - local
        x[f"mobility_over_uniform_{channel}"] = x[f"mobility_{channel}"] - x[f"uniform_{channel}"]
        test = x.index >= TEST_START
        offsite = x.loc[test, f"mobility_{channel}"]
        diagnostic[channel] = {
            "mobility_site_correlation": (offsite + local[test]).corr(local[test]),
            "sd_mobility_minus_site": offsite.std(),
            "sd_mobility_minus_uniform": x.loc[test, f"mobility_over_uniform_{channel}"].std(),
        }
    x["site_cooling"] = (x.site_temperature - 18).clip(lower=0)
    groups["site_weather"] = groups["calendar_load"] + [
        "site_temperature",
        "site_cooling",
        "site_rain",
    ]
    for label in ("uniform", "mobility"):
        groups[label] = groups["site_weather"] + [f"{label}_{c}" for c in weather]
    groups["uniform_and_mobility"] = groups["uniform"] + [
        f"mobility_over_uniform_{c}" for c in weather
    ]
    return x, groups, diagnostic


def predict(daily, weather, cell_by_site, weights):
    output, diagnostics, eligibility = [], {}, {}
    for site in SITES:
        x, groups, diagnostics[site] = designs(
            site, daily, weather, weights[site], cell_by_site[site]
        )
        y = daily[site].reindex(DATES)
        matched = x.notna().all(axis=1) & y.notna()
        after = DATES >= TEST_START
        label = after & y.notna()
        history = label & x[groups["calendar_load"]].notna().all(axis=1)
        local = history & x[groups["site_weather"]].notna().all(axis=1)
        eligibility[site] = {
            "complete_meter_target": int(label.sum()),
            "also_eligible_meter_history": int(history.sum()),
            "also_available_site_weather": int(local.sum()),
            "also_available_spatial_weather": int((after & matched).sum()),
            "available_spatial_weather_regardless_of_meter": int(
                (after & x[["mobility_temperature", "mobility_rain"]].notna().all(axis=1)).sum()
            ),
        }
        months = DATES[DATES >= TEST_START].to_period("M").unique()
        for month in months:
            # At 16:30 on D-1, D-2 is the latest completed electricity target day.
            train = matched & (month.start_time - pd.DateOffset(days=2) >= DATES)
            test = matched & after & (DATES.to_period("M") == month)
            if not test.any():
                continue
            if train.sum() < 100:
                raise ValueError(f"Insufficient training labels for {site}/{month}")
            part = pd.DataFrame({"site": site, "actual": y[test], "training_days": train.sum()})
            for method, columns in groups.items():
                model = make_pipeline(StandardScaler(), Ridge(alpha=ALPHA))
                model.fit(x.loc[train, columns], y[train])
                part[method] = np.maximum(0, model.predict(x.loc[test, columns]))
            output.append(part)
    return pd.concat(output), diagnostics, eligibility, list(groups)


def score(f, methods):
    f = f.rename_axis("day").reset_index()
    dates = DATES[DATES >= TEST_START]
    actual = f.pivot(index="day", columns="site", values="actual").reindex(
        index=dates, columns=SITES
    )
    errors = np.stack(
        [
            (
                f.pivot(index="day", columns="site", values=m).reindex(index=dates, columns=SITES)
                - actual
            ).abs()
            for m in methods
        ]
    )
    actual = actual.to_numpy()
    denom = np.nansum(actual, axis=0)
    nmae = 100 * np.nansum(errors, axis=1) / denom
    scores = dict(zip(methods, nmae.mean(axis=1), strict=True))
    site_scores = {s: dict(zip(methods, nmae[:, j], strict=True)) for j, s in enumerate(SITES)}
    rng = np.random.default_rng(SEED)
    starts = rng.integers(len(dates), size=(BOOTSTRAPS, (len(dates) + BLOCK - 1) // BLOCK))
    samples = ((starts[:, :, None] + np.arange(BLOCK)) % len(dates)).reshape(BOOTSTRAPS, -1)[
        :, : len(dates)
    ]
    bs_denom = np.nansum(actual[samples], axis=1)
    contrasts = {}
    for a, b in [
        ("site_weather", "calendar_load"),
        ("uniform", "site_weather"),
        ("mobility", "site_weather"),
        ("mobility", "uniform"),
        ("uniform_and_mobility", "uniform"),
    ]:
        err_diff = errors[methods.index(a)] - errors[methods.index(b)]
        delta = 100 * np.nansum(err_diff[samples], axis=1) / bs_denom
        contrasts[f"{a}_minus_{b}"] = {
            "nmae_pp": scores[a] - scores[b],
            "paired_date_block_95_pp": np.quantile(delta.mean(axis=1), [0.025, 0.975]).tolist(),
        }
    return {
        "scored_site_days": len(f),
        "scored_dates": f.day.nunique(),
        "complete_cases_by_site": f.site.value_counts().to_dict(),
        "first_fold_training_days_by_site": f.groupby("site").training_days.min().to_dict(),
        "equal_site_nmae_pct": scores,
        "site_nmae_pct": site_scores,
        "contrasts": contrasts,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, default=DATA_DIR.parents[1] / "mobility2.zip")
    parser.add_argument("--output", type=Path, default=REPORTS_DIR / "mobility2/forecast.json")
    args = parser.parse_args()
    cells, cell_by_site, weights, coverage = spatial_weights(args.archive)
    weather = daily_weather(cells)
    forecast, diagnostics, eligibility, methods = predict(
        daily_import(), weather, cell_by_site, weights
    )
    result = {
        "outcome": "complete fixed-roster daily metered electricity import in kWh",
        "exposure": "Calendar-2024 origin weights, held fixed in retrospective prediction. 2011 E/W population-weighted centroids within 30 km of an archived 0.25-degree IFS grid point. Both spatial controls use exactly the same origins. Uniform assigns equal weight to each supported origin, mobility weights by visits.",
        "timing": "Issue 16:30 Europe/London D−1. IFS control run 00Z D−1. 6-hourly temperatures interpolated and averaged over the target civil day; cumulative precipitation differenced at its boundaries. All meter lags and training outcomes end by D−2. As-issued gridded temperatures and rain used; electricity reading publication times and delivery of 2024 weights are unknown.",
        "model": "Separate standardized ridge regression per hospital and specification, alpha 10, expanding monthly refits from 2024-03-01. Site model adds temperature, cooling above 18°C and rain to weekday, holiday, season, day length and meter lags. Spatial models add mean temperature and rain deviations from site forecasts. Final nested model adds mobility minus uniform differences.",
        "evaluation": "All case-complete dates 2025-01-02 through 2026-05-08. The first hypothetical forecast is issued after the 2024 origin-weight reference year, conditional on weights being available. Each hospital's absolute errors divided by its total import, then averaged equally across sites. Paired date intervals use 2,000 synchronized circular 14-calendar-day block resamples, seed 20261126. Negative differences mean lower forecast error.",
        "candidate_dates": int((DATES >= TEST_START).sum()),
        "archived_grid_cells": len(cells),
        "spatial_coverage": coverage,
        "test_date_eligibility": eligibility,
        "forecast_signal_test_dates": diagnostics,
        "scores": score(forecast, methods),
        "attribution": ATTRIBUTION,
        "forecast_source": FORECAST_SOURCE,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
