"""Match National Highways WebTRIS daily flows to existing NHS site-day forecasts.

Only public detector IDs and dates go to WebTRIS. Raw responses and all site-level
joins remain in the ignored data tree. Run this before traffic_webtris_signal.py.
"""

import json
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd
import requests
from sklearn.neighbors import BallTree
from urllib3.util.retry import Retry

from sense_energy.config import EXTERNAL_DIR, GEO_DIR, INTERIM_DIR, LOCAL_TZ, REPORTS_DIR

BASE = "https://webtris.nationalhighways.co.uk/api/v1.0/"
CACHE = EXTERNAL_DIR / "dft" / "webtris"
JOIN = INTERIM_DIR / "traffic_webtris_forecast_days.parquet"
ARCHIVE = REPORTS_DIR / "forecast_record" / "site_days.parquet"
START, END = pd.Timestamp("2023-09-01"), pd.Timestamp("2026-05-08")
MAX_KM = 5


def fetch(endpoint, cache_name, params=None):
    path = CACHE / cache_name
    if path.exists():
        return json.loads(path.read_bytes())
    path.parent.mkdir(parents=True, exist_ok=True)
    with requests.Session() as session:
        retry = Retry(total=3, backoff_factor=0.5, status_forcelist=[429, 500, 502, 503, 504])
        session.mount("https://", requests.adapters.HTTPAdapter(max_retries=retry))
        response = session.get(BASE + endpoint, params=params, timeout=55)
        response.raise_for_status()
        data = {} if response.status_code == 204 else response.json()
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(data, separators=(",", ":")))
    temp.replace(path)
    return data


def counter_quality(counter):
    response = fetch(
        "quality/overall",
        f"screen_jan2024/{counter}.json",
        {"sites": counter, "start_date": "01012024", "end_date": "31012024"},
    )
    return float(response.get("data_quality") or 0)


def match_counters(locations):
    catalog = pd.DataFrame(fetch("sites", "sites.json")["sites"]).dropna(
        subset=["Latitude", "Longitude"]
    )
    if not catalog.Id.is_unique:
        raise ValueError("Duplicate WebTRIS site IDs")
    # Rank by distance, breaking exact ties by detector ID below.
    catalog = catalog.sort_values("Id", key=lambda x: x.astype(int)).reset_index(drop=True)
    tree = BallTree(np.radians(catalog[["Latitude", "Longitude"]]), metric="haversine")
    positions, distances = tree.query_radius(
        np.radians(locations[["latitude", "longitude"]]),
        r=MAX_KM / 6371.0088,
        sort_results=True,
        return_distance=True,
    )
    detector_ids = catalog.Id.to_numpy()
    candidates = pd.DataFrame(
        [
            (site, detector_ids[j], d * 6371.0088)
            for site, ids, km in zip(locations.index, positions, distances, strict=True)
            for j, d in zip(ids, km, strict=True)
        ],
        columns=["site_code", "detector_id", "distance_km"],
    )
    candidates = candidates.sort_values(["distance_km", "detector_id"])
    data = {}
    for rank in range(max(map(len, positions), default=0)):
        unassigned = candidates[~candidates.site_code.isin(data)]
        next_row = unassigned.groupby("site_code", sort=False).nth(rank)
        if next_row.empty:
            break
        ids = next_row.detector_id.unique().tolist()
        with ThreadPoolExecutor(max_workers=4) as pool:
            quality = dict(zip(ids, pool.map(counter_quality, ids), strict=True))
        for row in next_row.itertuples():
            if quality[row.detector_id] >= 95:
                data[row.site_code] = (row.detector_id, row.distance_km, quality[row.detector_id])
    return (
        pd.DataFrame.from_dict(
            data,
            orient="index",
            columns=["detector_id", "distance_km", "screen_jan2024_quality_pct"],
        )
        .rename_axis("site_code")
        .reset_index()
    )


def public_daily(counter):
    dates = {"start_date": START.strftime("%d%m%Y"), "end_date": END.strftime("%d%m%Y")}
    tag = f"{counter}_{dates['start_date']}_{dates['end_date']}.json"
    q = fetch("quality/daily", "quality/" + tag, {"siteid": counter, **dates})
    monthly = fetch(
        "reports/monthly", "flow/" + tag, {"sites": counter, **dates, "page": 1, "page_size": 100}
    )
    months = monthly.get("MonthCollection", [])
    if monthly.get("Header", {}).get("row_count", 0) != len(months):
        raise ValueError(f"Incomplete WebTRIS report for {counter}")
    flows = []
    for month in months:
        if str(month["SiteId"]) != counter:
            raise ValueError("Unexpected detector in WebTRIS monthly output")
        first = pd.to_datetime(month["Month"], format="%B %Y")
        for item in month["Days"]:
            day = first.replace(day=int(item["DayNumber"]))
            if day.strftime("%a") != item["DayName"][:3]:
                raise ValueError(f"Weekday mismatch in WebTRIS monthly output for {counter}/{day}")
            flows.append((day, item["FlowValue"]))
    f = pd.DataFrame(flows, columns=["day", "reported_vehicles"])
    f["reported_vehicles"] = pd.to_numeric(f.reported_vehicles, errors="coerce")
    quality = pd.DataFrame(
        [(pd.Timestamp(r["Date"]), r["Quality"]) for r in q.get("Qualities", [])],
        columns=["day", "quality_pct"],
    )
    if not f.day.is_unique or not quality.day.is_unique:
        raise ValueError(f"Duplicate detector-days in WebTRIS for {counter}")
    f = (
        pd.DataFrame({"day": pd.date_range(START, END)})
        .merge(f, how="left", on="day")
        .merge(quality, how="left", on="day")
    )
    f["detector_id"] = counter
    # Archive quality is a rounded percentage of minutes. Retain the reported total as provenance.
    f["vehicles"] = f.reported_vehicles.where(f.quality_pct.eq(100) & f.reported_vehicles.ge(0))
    series = f.set_index("day").vehicles
    lagged = pd.concat([series.shift(7 * week) for week in range(9, 17)], axis=1)
    supported = lagged.count(axis=1) >= 4
    f["historical_vehicles"] = lagged.loc[supported].median(axis=1).reindex(series.index).to_numpy()
    return f


def main():
    record = pd.read_parquet(ARCHIVE, filters=[("model", "==", "chronos2_ifs")])
    sites = (
        pd.read_parquet(GEO_DIR / "sites_geo.parquet")
        .set_index("site_code")
        .loc[record.site_code.unique()]
    )
    mapped = match_counters(sites.dropna(subset=["latitude", "longitude"]))
    if mapped.empty:
        raise ValueError("No qualifying National Highways detector found")
    with ThreadPoolExecutor(max_workers=4) as pool:
        measured = pd.concat(
            pool.map(public_daily, sorted(mapped.detector_id.unique())), ignore_index=True
        )
    panel = record.loc[
        record.day.between("2024-01-01", END), ["site_code", "day", "a", "bias_pct", "ae"]
    ].rename(columns={"a": "actual_kwh", "ae": "sum_halfhour_absolute_error_kwh"})
    panel["forecast_kwh"] = panel.actual_kwh * (1 + panel.pop("bias_pct") / 100)
    # The legacy daily table retains exactly 48 scored intervals. On a 50-slot
    # autumn day, a 48-pair sum is partial. Keep the date key and mask that sum.
    day = panel.day
    hours = (day + pd.DateOffset(days=1)).dt.tz_localize(LOCAL_TZ) - day.dt.tz_localize(LOCAL_TZ)
    panel["expected_half_hours"] = (hours.dt.total_seconds() / 1800).astype(int)
    panel.loc[
        panel.expected_half_hours.ne(48),
        ["actual_kwh", "forecast_kwh", "sum_halfhour_absolute_error_kwh"],
    ] = np.nan
    panel = panel.merge(mapped, how="left", on="site_code", validate="many_to_one")
    panel = panel.merge(measured, how="left", on=["detector_id", "day"], validate="many_to_one")
    if panel.duplicated(["site_code", "day"]).any():
        raise ValueError("Duplicate rows in the joined panel")
    JOIN.parent.mkdir(parents=True, exist_ok=True)
    panel.to_parquet(JOIN, index=False)
    print(
        f"{len(panel):,} forecast site-days, {len(mapped)} matched sites, {mapped.detector_id.nunique()} detectors, {panel.vehicles.notna().sum():,} dated flows"
    )


if __name__ == "__main__":
    main()
