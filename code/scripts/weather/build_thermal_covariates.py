"""Build the shared station and 00 UTC day-ahead IFS thermal covariate panels."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.spatial.distance import squareform

from sense_energy.config import EXTERNAL_DIR, GEO_DIR, INTERIM_DIR
from sense_energy.data.isd import haversine_km
from sense_energy.features.thermal import BASES, LOCAL, degree_days, free_running, geometry

OUT = INTERIM_DIR / "thermal"
DATES = pd.date_range("2022-11-01", "2026-05-09")
EDGES = pd.date_range(
    DATES[0], DATES[-1] + pd.Timedelta(days=1), freq="30min", tz=LOCAL
).tz_convert("UTC")
MID = EDGES[:-1] + pd.Timedelta(minutes=15)
DAY = MID.tz_convert(LOCAL).tz_localize(None).normalize()
STEPS = np.arange(18, 49, 6)


def local_sites():
    return (
        pd.read_parquet(GEO_DIR / "sites_geo.parquet")
        .dropna(subset=["latitude", "longitude"])
        .set_index("site_code")
        .sort_index()
    )


def aggregate(values, sites, name, full=True):
    wide = pd.DataFrame(values, index=DAY, columns=sites)
    g = wide.groupby(level=0)
    result = g.mean()
    if full:
        result = result.where(g.count().eq(g.size(), axis=0))
    result.index.name = "date"
    result.columns.name = "site_code"
    return result.stack(future_stack=True).rename(name)


def output_halfhour(matrix, sites, name):
    # Partition by calendar year. Datetime is the start of the delivery half hour.
    for year in DATES.year.unique():
        mask = DAY.year == year
        frame = pd.DataFrame(matrix[mask], index=EDGES[:-1][mask], columns=sites)
        frame.index.name = "datetime"
        frame.to_parquet(OUT / f"{name}_{year}.parquet", compression="zstd")


def indoor(matrix, sites, prefix):
    height = geometry(EXTERNAL_DIR / "eric_2020_21/site.csv", sites)
    update = geometry(EXTERNAL_DIR / "eric_2022_23/site.csv", sites).combine_first(height)
    # First target issued after the 14 December 2023 ERIC publication.
    k = DAY.searchsorted(pd.Timestamp("2023-12-15"))
    inside = np.concatenate([free_running(matrix[:k], height), free_running(matrix[k:], update)])
    output_halfhour(inside, sites, prefix + "_free_running")
    return aggregate(inside, sites, prefix + "_free_running_c")


def forecast(sites):
    src = EXTERNAL_DIR / "weather/ifs_ens/sites"
    matrix = np.full((len(MID), len(sites)), np.nan, dtype=np.float32)
    out = []
    for d, positions in pd.Series(np.arange(len(MID)), index=DAY).groupby(level=0):
        run = (d - pd.Timedelta(days=1)).tz_localize("UTC")
        file = src / f"{run:%Y%m%d}T00z.parquet"
        if not file.exists():
            continue
        raw = pq.read_table(
            file,
            columns=["site_code", "run_time", "step_hours", "member", "grid", "t2m"],
            filters=[("step_hours", "in", STEPS.tolist())],
        ).to_pandas()
        if not raw.run_time.eq(run).all() or not raw.grid.eq(raw.grid.iloc[0]).all():
            raise ValueError(file)
        data = raw.pivot(index=["site_code", "member"], columns="step_hours", values="t2m").reindex(
            columns=STEPS
        )
        temps = data.to_numpy(dtype=float) - 273.15
        begin, end = EDGES[positions.iloc[0]], EDGES[positions.iloc[-1] + 1]
        lo, hi = (begin - run).total_seconds() / 3600, (end - run).total_seconds() / 3600
        knots = np.r_[lo, STEPS[(lo < STEPS) & (hi > STEPS)], hi]

        def at(t, temps):
            j = np.clip(np.searchsorted(STEPS, t, side="right") - 1, 0, len(STEPS) - 2)
            w = (t - STEPS[j]) / (STEPS[j + 1] - STEPS[j])
            return temps[:, j] * (1 - w) + temps[:, j + 1] * w

        path = at(knots, temps)
        features = pd.DataFrame(degree_days(knots, path), index=data.index)
        control = features.xs(0, level="member").add_prefix("issued_")
        # Compute the transform for each path before averaging ensemble members.
        members = features.groupby(level="site_code")
        ensemble = members.mean().where(members.count() >= 26).add_prefix("issued_ens_")
        block = control.join(ensemble)
        block["issued_members"] = members.count().min(axis=1)
        block["issued_run_utc"] = run
        block["issued_grid"] = raw.grid.iloc[0]
        block["date"] = d
        out.append(block.reset_index())
        target = np.arange(lo + 0.25, hi, 0.5)
        ctrl = data.index.get_level_values("member") == 0
        csites = data.index.get_level_values("site_code")[ctrl]
        ok = csites.isin(sites)
        # Interpolate only the control path for the thermal state.
        temps = temps[ctrl][ok]
        matrix[np.ix_(positions.to_numpy(), sites.get_indexer(csites[ok]))] = at(target, temps).T
    df = pd.concat(out).set_index(["date", "site_code"]).sort_index()
    output_halfhour(matrix, sites, "issued_temp")
    df = df.join(indoor(matrix, sites, "issued"))
    df.to_parquet(OUT / "issued_daily.parquet", compression="zstd")
    print("issued", len(df), df.index.get_level_values("date").nunique(), flush=True)


def stations(site_frame):
    src = EXTERNAL_DIR / "ghcnh"
    codes = pd.read_csv(src / "stations.csv").set_index("station")
    files = pd.read_csv(src / "manifest.csv")
    by_station = files.assign(station=files.key.str.split("_").str[-2]).groupby("station")
    series, stats = {}, []
    times = MID.to_numpy(dtype="datetime64[s]").astype("int64")
    for station, rows in by_station:
        obs = pd.concat(
            [pd.read_parquet(src / "native" / Path(key).name) for key in rows.key],
            ignore_index=True,
        )
        # UK reports from modern NOAA feeds use 1 = good, 4 = calculated.
        # Source 412 in the 2026 archive supplies a value with no legacy flag.
        # Retain these separately identifiable, range-screened measurements.
        source = obs.temperature_Source_Code
        flag = obs.temperature_Quality_Code
        ok = (source.isin(["220", "221", "222", "223", "347", "348"]) & flag.eq("1")) | (
            source.isin(["313", "314", "315", "322", "335", "343", "344", "346"])
            & flag.isin(["1", "5"])
        )
        ok |= source.eq("412") & flag.isna()
        obs = obs[ok & obs.temperature.between(-50, 55)].copy()
        obs["time"] = pd.to_datetime(obs.DATE, utc=True)
        obs = obs[
            obs.time.between(EDGES[0] - pd.Timedelta(hours=2), EDGES[-1] + pd.Timedelta(hours=2))
        ]
        s = obs.groupby("time").temperature.mean().sort_index()
        if len(s) < 2:
            continue
        stamp = s.index.to_numpy(dtype="datetime64[s]").astype("int64")
        right = np.searchsorted(stamp, times)
        li = (right - 1).clip(0, len(s) - 1)
        ri = right.clip(0, len(s) - 1)
        valid = (stamp[ri] - stamp[li] <= 5400) & (stamp[li] <= times) & (times <= stamp[ri])
        valid |= stamp[ri] == times
        series[station] = np.where(valid, np.interp(times, stamp, s.to_numpy()), np.nan).astype(
            "float32"
        )
        delta = np.diff(stamp) / 60
        stats.append(
            dict(
                station=station,
                reports=len(s),
                source412_unflagged_rows=int(obs.temperature_Source_Code.eq("412").sum()),
                median_minutes=np.median(delta),
                subhourly_intervals=int((delta < 60).sum()),
                first=s.index[0],
                last=s.index[-1],
            )
        )
    pd.DataFrame(stats).to_csv(OUT / "station_cadence.csv", index=False)
    ids = pd.Index(series)
    loc = codes.loc[ids]
    dist = haversine_km(loc.lat, loc.lon, loc.lat, loc.lon)
    # Group co-located ICAO and WMO records before interpolation across stations.
    groups = fcluster(
        linkage(squareform(dist, checks=False), method="complete"), t=1.5, criterion="distance"
    )
    tab = pd.DataFrame(series)
    byloc = tab.T.groupby(groups).mean().T
    centers = loc[["lat", "lon"]].groupby(groups).mean()
    km = haversine_km(site_frame.latitude, site_frame.longitude, centers.lat, centers.lon)
    arr = byloc.to_numpy()
    shape = (len(MID), len(site_frame))
    blend = np.full(shape, np.nan, dtype="float32")
    count = np.zeros(shape, dtype="uint8")
    kmmean = np.full(shape, np.nan, dtype="float32")
    links = []
    for j, site in enumerate(site_frame.index):
        w = np.zeros(len(MID))
        acc = w.copy()
        dist_sum = w.copy()
        for k in np.argsort(km[j]):
            if km[j, k] > 60:
                break
            mask = (count[:, j] < 3) & np.isfinite(arr[:, k])
            if not mask.any():
                continue
            weight = 1 / max(km[j, k], 3) ** 2
            w[mask] += weight
            acc[mask] += weight * arr[mask, k]
            dist_sum[mask] += weight * km[j, k]
            count[mask, j] += 1
            links.append(
                dict(
                    site_code=site,
                    location=centers.index[k],
                    station_ids="|".join(ids[groups == centers.index[k]]),
                    km=km[j, k],
                    half_hours=int(mask.sum()),
                )
            )
        blend[:, j] = acc / np.where(w > 0, w, np.nan)
        kmmean[:, j] = dist_sum / np.where(w > 0, w, np.nan)
    sites = site_frame.index
    pd.DataFrame(links).to_csv(OUT / "site_station_links.csv", index=False)
    output_halfhour(blend, sites, "observed_temp")
    output_halfhour(count, sites, "observed_nstations")
    columns = [
        aggregate(blend, sites, "obs_temp_c"),
        aggregate(count, sites, "obs_nstations"),
        aggregate(kmmean, sites, "obs_distance_km", False),
        aggregate(count > 0, sites, "obs_coverage"),
        aggregate(count >= 2, sites, "obs_multistation_share"),
        indoor(blend, sites, "obs"),
    ]
    hours = pd.Series(0.5, index=DAY).groupby(level=0).sum().rename_axis("date")
    for name, (base, sgn) in BASES.items():
        hinge = aggregate(np.maximum(0, sgn * (blend - base)), sites, "obs_" + name)
        columns.append(hinge.mul(hours / 24, level="date").rename(hinge.name))
    df = pd.concat(columns, axis=1)
    df.to_parquet(OUT / "observed_daily.parquet", compression="zstd")
    print(
        "observations",
        len(series),
        "identifiers",
        len(centers),
        "locations",
        len(links),
        "links",
        flush=True,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", choices=["stations", "forecast"])
    arg = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    loc = local_sites()
    if arg.source == "stations":
        stations(loc)
    else:
        forecast(loc.index)
