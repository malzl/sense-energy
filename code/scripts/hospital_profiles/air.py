"""Surface CAMS forecasts at the grid cells nearest to NHS hospital postcodes."""

import argparse
from zipfile import ZipFile

import netCDF4 as nc
import numpy as np
import pandas as pd
from cams_geo import check_grid
from cohort import DATA, OUT, cohort
from threadpoolctl import threadpool_limits

DEST = OUT / "air"
SOURCE = DATA / "external/weather/cams_air"
FIELDS = {
    "pm2p5_conc": "pm25",
    "pm10_conc": "pm10",
    "no2_conc": "no2",
    "o3_conc": "o3",
    "so2_conc": "so2",
    "co_conc": "co",
}
RUNS = pd.date_range("2024-05-24", "2026-05-07")


def read(d, r, partial=False):
    """Match each UK date to hourly points in the previous 00 UTC forecast."""
    DEST.mkdir(parents=True, exist_ok=True)
    daily = {k: np.full((len(d), len(r)), np.nan) for k in FIELDS.values()}
    extra = {
        k: np.full_like(daily["pm25"], np.nan) for k in [*FIELDS.values(), "no2_rush", "o3_8h"]
    }
    taken = []
    baseline = None
    hours = 0
    reversals = {name: 0 for name in FIELDS.values()}
    grid = None
    for path in sorted(SOURCE.glob("????-??-??_????-??-??.zip")):
        start, stop = path.stem.split("_")
        dates = pd.date_range(start, stop)
        assert dates.isin(RUNS).all()
        with ZipFile(path) as z:
            assert len(z.namelist()) == len(dates)
            for run in dates:
                day = run + pd.offsets.Day(1)
                loc = d.get_loc(day)
                assert np.isnan(daily["pm25"][loc]).all()
                valid = pd.date_range(
                    day, day + pd.offsets.Day(1), inclusive="left", freq="h", tz="Europe/London"
                )
                leads = (
                    (valid.tz_convert("UTC") - run.tz_localize("UTC")).total_seconds() / 3600
                ).to_numpy()
                assert np.all(leads == leads.astype(int))
                take = leads.astype(int) - 23
                assert (take >= 0).all() and (take <= 24).all() and len(take) in [23, 24, 25]
                rush = np.isin(valid.hour, [7, 8, 9, 16, 17, 18])
                assert rush.sum() == 6
                key = f"ENS_FORECAST_{run.date()}.nc"
                with nc.Dataset("forecast", memory=z.read(key)) as f:
                    assert run.strftime("%Y%m%d") in f.FORECAST
                    np.testing.assert_array_equal(f["time"][:], np.arange(23, 48))
                    np.testing.assert_array_equal(f["level"][:], [0])
                    lat, lon = (np.array(f[k][:], dtype=float) for k in ["latitude", "longitude"])
                    if baseline is None:
                        baseline = np.r_[lat, lon]
                        iy, ix, unique = check_grid(r, lat, lon, output=DEST / "geo.csv")
                        grid = np.ravel_multi_index((iy, ix), (len(lat), len(lon)))
                    np.testing.assert_array_equal(np.r_[lat, lon], baseline)
                    for code, name in FIELDS.items():
                        var = f[code]
                        assert var.units == "µg/m3" and var.cell_methods == "time: point"
                        assert var.dimensions == ("time", "level", "latitude", "longitude")
                        vals = var[:][:, 0, iy, ix][take]
                        assert vals.shape == (len(valid), len(r))
                        assert not np.ma.getmaskarray(vals).any() and np.isfinite(vals).all()
                        reversals[name] += int((vals < 0).sum())
                        assert vals.min() >= -1e-3
                        v = np.maximum(0, np.asarray(vals, dtype=float))
                        daily[name][loc] = v.mean(0)
                        extra[name][loc] = v.max(0)
                        if name == "no2":
                            extra["no2_rush"][loc] = v[rush].mean(0)
                        if name == "o3":
                            extra["o3_8h"][loc] = (
                                np.lib.stride_tricks.sliding_window_view(v, 8, axis=0)
                                .mean(-1)
                                .max(0)
                            )
                hours += len(valid)
                taken.append(run)
    assert taken and grid is not None
    if not partial:
        np.testing.assert_array_equal(pd.DatetimeIndex(taken), RUNS)
    rows = []
    # Each source grid cell enters the study-area summaries only once.
    for name, val in daily.items():
        valid = np.isfinite(val[:, 0])
        assert valid.sum() == len(taken)
        assert np.isfinite(val[valid]).all()
        for cell, ix in zip(grid[unique], unique, strict=True):
            np.testing.assert_array_equal(
                val[:, grid == cell], np.repeat(val[:, [ix]], (grid == cell).sum(), axis=1)
            )
        for month in d[valid].to_period("M").unique():
            ok = valid & (d.to_period("M") == month)
            x = val[ok][:, unique]
            rows.append(
                dict(
                    species=name,
                    month=str(month),
                    dates=ok.sum(),
                    sites=len(r),
                    cells=len(unique),
                    median=np.median(x),
                    p90=np.quantile(x, 0.9),
                    maximum=x.max(),
                    mean_spatial_sd=x.std(1).mean(),
                    mean_temporal_sd=x.std(0).mean(),
                )
            )
    pd.DataFrame(rows).to_csv(DEST / "coverage.csv", index=False, float_format="%.8g")
    pd.DataFrame(
        [
            dict(
                first_run=min(taken).date(),
                last_run=max(taken).date(),
                runs=len(taken),
                hours=hours,
                sites=len(r),
                cells=len(unique),
                missing_runs=len(RUNS) - len(taken),
                **{f"negative_{key}": num for key, num in reversals.items()},
            )
        ]
    ).to_csv(DEST / "audit.csv", index=False)
    print(
        "CAMS",
        len(taken),
        "of",
        len(RUNS),
        "runs,",
        hours,
        "valid hours,",
        len(unique),
        "cells",
        reversals,
        flush=True,
    )
    return daily, extra, unique


def variability(d, fields, unique):
    """Split daily variance into common date, stable geography and local variation."""
    rows = []
    for label, days in [
        ("earlier", (d >= "2024-06-01") & (d < "2025-05-31")),
        ("later", d >= "2025-06-01"),
    ]:
        for key, grid in fields.items():
            x = grid[days][:, unique]
            assert np.isfinite(x).all()
            common = x.mean(axis=1, keepdims=True)
            place = x.mean(axis=0, keepdims=True)
            residual = x - common - place + x.mean()
            variance = x.var()
            parts = np.array([common.var(), place.var(), residual.var()])
            np.testing.assert_allclose(variance, parts.sum())
            rows.append(
                dict(
                    period=label,
                    pollutant=key,
                    dates=len(x),
                    cells=len(unique),
                    mean=x.mean(),
                    sd=x.std(),
                    mean_absolute_local_difference=np.abs(x - common).mean(),
                    min_cell_mean=place.min(),
                    max_cell_mean=place.max(),
                    pct_time=100 * parts[0] / variance,
                    pct_place=100 * parts[1] / variance,
                    pct_local_time=100 * parts[2] / variance,
                )
            )
    pd.DataFrame(rows).to_csv(DEST / "variability.csv", index=False, float_format="%.8g")


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument(
        "--partial", action="store_true", help="Audit the subset of zip archives available offline"
    )
    cli.add_argument("--analyse", action="store_true", help="Run Part I on the complete panel")
    cli.add_argument(
        "--forecast-checks",
        action="store_true",
        help="Run the separate Part II error comparisons and forecast ablations",
    )
    args = cli.parse_args()
    with threadpool_limits(limits=1):
        d, r, *_ = cohort()
        daily, extra, unique = read(d, r, partial=args.partial)
        if args.partial and (args.analyse or args.forecast_checks):
            cli.error("Published analyses need the complete air quality archive.")
        if args.analyse:
            import air_observed

            variability(d, daily, unique)
            air_observed.run(d, r, daily, unique=unique)
        if args.forecast_checks:
            import air_forecast
            import air_groups

            air_groups.run(d, r, daily, unique=unique)
            air_forecast.run(d, r, daily, extra, unique)
