"""Matched local temperature paths. Contains ECMWF open data and NOAA GHCNh.

Run from the repository root. Read only the weather files and station/grid
metadata. No energy observations, network, GPU, imputation or forecast refit.
Individual paths, station matches and site metadata stay in memory.
"""

import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd


def _readers():
    # The existing validated readers take their lead grid from a module global.
    # Load a private copy so importing this file cannot change the paired study.
    spec = importlib.util.spec_from_file_location(
        "_weather_paths_readers", Path(__file__).with_name("weather_updates.py")
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    module.STEPS = np.arange(12, 49, 6)
    return module


weather = _readers()
LEADS = weather.STEPS.astype("timedelta64[h]")


def _six_hourly(station):
    """Same GHCNh screening as weather_updates, retaining 06 and 18 UTC too."""
    data = []
    for year in range(2024, 2027):
        path = weather.OBS / "native" / f"GHCNh_{station}_{year}.parquet"
        if not path.exists():
            continue
        x = pd.read_parquet(
            path,
            columns=["DATE", "temperature", "temperature_Source_Code", "temperature_Quality_Code"],
        )
        source, flag = x.temperature_Source_Code, x.temperature_Quality_Code
        ok = (
            (source.isin(["220", "221", "222", "223", "347", "348"]) & flag.eq("1"))
            | (
                source.isin(["313", "314", "315", "322", "335", "343", "344", "346"])
                & flag.isin(["1", "5"])
            )
            | (source.eq("412") & flag.isna())
        )
        t = pd.to_datetime(x.DATE, utc=True).dt.tz_localize(None)
        x = x.loc[ok & x.temperature.between(-50, 55) & t.eq(t.dt.floor("6h"))]
        data.append(x.temperature.set_axis(t.loc[x.index]))
    return pd.concat(data).groupby(level=0).mean() if data else pd.Series(dtype=float)


def _stations():
    # Retain exactly the paired study's cell order and its pre-2025 eligibility.
    cells, sites, reference = weather.station_panel()
    chosen = {}
    for row in pd.read_csv(weather.OBS / "stations.csv").itertuples():
        ij = weather.cell(row.lat, row.lon)
        i, j = ij
        dy, dx = weather.LAT[i] - row.lat, weather.LON[j] - row.lon
        if ij not in cells or max(abs(dx), abs(dy)) > 0.125:
            continue
        z = _six_hourly(row.station)
        if (
            z.empty
            or ((z.index < pd.Timestamp("2025-01-01")) & (z.index.hour % 12 == 0)).sum() < 100
        ):
            continue
        distance = np.hypot(dy, np.cos(np.radians(row.lat)) * dx)
        if ij not in chosen or distance < chosen[ij][0]:
            chosen[ij] = distance, z
    obs = pd.concat([chosen[key][1] for key in cells], axis=1, ignore_index=True)
    pd.testing.assert_frame_equal(obs.loc[obs.index.hour % 12 == 0], reference)
    return cells, sites, obs


def _runs(system, cells, sites, obs):
    paths = (
        (weather.WEATHER / "ifs_ens/sites").glob("*.parquet")
        if system == "IFS"
        else (weather.WEATHER / "aifs_ens").glob("*.nc")
    )
    parts = []
    counts = np.zeros(4, dtype=int)
    for path in sorted(paths):
        if path.name < "20240301":  # restrict IFS to its 0.25 degree archive
            continue
        run = pd.to_datetime(path.stem, format="%Y%m%dT%Hz").as_unit("ns")
        assert run.hour in (0, 12)
        valid = run.to_datetime64() + LEADS
        if system == "IFS" and not (
            valid[-1] < np.datetime64("2025-07-01") or valid[0] >= np.datetime64("2025-07-05")
        ):
            continue
        forecast = (
            weather.read_ifs(path, sites, run)
            if system == "IFS"
            else weather.read_aifs(path, cells, run)
        )
        # A member retains its physical identity across all seven forecast times.
        x = forecast.transpose(1, 2, 0) - 273.15
        y = obs.reindex(valid).to_numpy().T
        complete_x = np.isfinite(x).all(axis=(1, 2))
        complete_y = np.isfinite(y).all(axis=1)
        ok = complete_x & complete_y
        counts += [len(x), complete_x.sum(), complete_y.sum(), ok.sum()]
        if ok.any():
            issue = np.full(ok.sum(), run.to_datetime64(), dtype="datetime64[ns]")
            parts.append((x[ok], y[ok], np.flatnonzero(ok), issue))
    print(system, "station-runs (eligible dates, full forecasts, full observations, both)", *counts)
    x, y, unit, issue = (np.concatenate(z) for z in zip(*parts, strict=True))
    assert x.shape == (len(y), 50, 7) and y.shape == (len(unit), 7)
    assert np.all((x > -60) & (x < 60)) and np.all(np.isfinite(y))
    assert len(np.unique(np.stack((unit, issue.astype(np.int64)), axis=1), axis=0)) == len(y)
    return x, y, unit, issue


def panels():
    """Yield name, [case,50,7] Celsius paths, [case,7] observations, unit, UTC issue."""
    cells, sites, obs = _stations()
    for system in ("IFS", "AIFS"):
        x, y, unit, issue = _runs(system, cells, sites, obs)
        fit = issue + LEADS[-1] < np.datetime64("2025-07-01")
        later = issue + LEADS[0] >= np.datetime64("2025-07-05")
        assert np.all(fit ^ later)
        groups = [("IFS-fit", fit), ("IFS", later)] if system == "IFS" else [("AIFS", later)]
        for label, keep in groups:
            assert keep.any()
            yield label, x[keep], y[keep], unit[keep], issue[keep]


if __name__ == "__main__":
    print("Contains ECMWF open data. NOAA GHCNh exact UTC temperature reports. Celsius.")
    print("Perturbations 1-50. Valid leads (hours)", *weather.STEPS)
    for name, _x, y, unit, issue in panels():
        assert issue.dtype == "datetime64[ns]" and np.issubdtype(unit.dtype, np.integer)
        targets = issue[:, None] + LEADS
        if name == "IFS-fit":
            last_fit = targets.max()
        else:
            assert last_fit < issue.min()
        print(
            name,
            len(y),
            "paths,",
            len(np.unique(unit)),
            "stations,",
            len(np.unique(issue)),
            "initialisations,",
            len(np.unique(targets)),
            "valid times,",
            "first and last valid UTC",
            targets.min(),
            targets.max(),
        )
