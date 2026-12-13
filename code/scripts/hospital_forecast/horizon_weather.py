"""Replay the 00 UTC ECMWF TIGGE control forecast available at a 16:30 UK issue."""

from datetime import timedelta
from functools import lru_cache

import numpy as np
import pandas as pd
import pyarrow.compute as pc
import pyarrow.dataset as ds
from design import DATES, OUT, load, positions
from horizon_design import LEADS, TZ

from sense_energy.config import DATA_DIR

SOURCE = DATA_DIR / "interim/forecast_tigge_ens.parquet"
HOUR = 3_600_000_000_000
DAY = 24 * HOUR


@lru_cache(maxsize=1)
def archive():
    sites = pd.Index(
        sorted(set().union(*[set(pd.read_csv(OUT / study / "roster.csv").site) for study in DATES]))
    )
    selected = (
        (ds.field("member") == 0)
        & (pc.hour(ds.field("run_time")) == 0)
        & ds.field("site_code").isin(sites)
    )
    data = (
        ds.dataset(SOURCE)
        .to_table(
            columns=["site_code", "run_time", "valid_time", "step_hours", "t2m"],
            filter=selected,
        )
        .to_pandas()
    )
    run = pd.DatetimeIndex(data.run_time).as_unit("ns").asi8
    valid = pd.DatetimeIndex(data.valid_time).as_unit("ns").asi8
    steps = data.step_hours.to_numpy(dtype=np.int64)
    if not (
        np.all(run % DAY == 0)
        and np.all(valid - run == steps * HOUR)
        and np.array_equal(np.unique(steps), np.arange(0, 73, 6))
    ):
        raise ValueError("TIGGE run dates or forecast steps differ from the expected 00 UTC grid")
    if data.duplicated(["site_code", "run_time", "step_hours"]).any():
        raise ValueError("Non-unique site temperature within a TIGGE control run")
    start = run.min()
    ix = (run - start) // DAY
    cube = np.full((ix.max() + 1, len(sites), 13), np.nan, dtype="float32")
    cube[ix, sites.get_indexer(data.site_code), steps // 6] = data.t2m.to_numpy() - 273.15
    return start, sites, cube


def temperature(keys, arrays, days_ahead):
    """Interpolate to target half-hours within one issued control path; unsupported slots are NaN."""
    origin, sites, cube = archive()
    target, valid = positions(keys)
    # Local calendar arithmetic first. Take the UTC midnight bearing the issue's local date.
    if days_ahead not in LEADS:
        raise ValueError(f"Unsupported issue lead {days_ahead}")
    issue_day = keys.day - timedelta(days=days_ahead)
    run = pd.DatetimeIndex(issue_day).tz_localize("UTC").as_unit("ns").asi8
    issue = pd.DatetimeIndex(issue_day + timedelta(hours=16, minutes=30)).tz_localize(TZ)
    if np.any(run + 8 * HOUR > issue.as_unit("ns").asi8):
        raise ValueError("00 UTC control had insufficient dissemination time")
    run_index = (run - origin) // DAY
    station = sites.get_indexer(keys.site)
    ns = arrays["utc"][target] - run[:, None]
    left = ns // (6 * HOUR)
    right = -(-ns // (6 * HOUR))
    use = (
        valid
        & (run_index[:, None] >= 0)
        & (run_index[:, None] < cube.shape[0])
        & (station[:, None] >= 0)
        & (left >= 0)
        & (right < cube.shape[2])
    )
    row, col = np.where(use)
    i, j = run_index[row], station[row]
    lo = cube[i, j, left[row, col]]
    hi = cube[i, j, right[row, col]]
    fraction = (ns[row, col] % (6 * HOUR)) / (6 * HOUR)
    result = np.full(target.shape, np.nan, dtype="float32")
    result[row, col] = lo + fraction * (hi - lo)
    return result


def main():
    from horizon_baselines import manifest

    for study in DATES:
        out, k, a = load(study)
        records = []
        for days in LEADS:
            frame = manifest(study, k, a, days, out)
            for name, mask in {
                "training": frame.split.eq("train"),
                "validation": frame.split.eq("validation"),
                "scheduled_test": frame.split.eq("test")
                & frame.scheduled.eq(True)
                & frame.eligible,
            }.items():
                keys = frame[mask]
                forecast = temperature(keys, a, days)
                observed = np.isfinite(forecast).sum(axis=1)
                records.append(
                    {
                        "study": study,
                        "split": name,
                        "issue_days_before_target": days,
                        "sites": keys.site.nunique(),
                        "target_dates": keys.day.nunique(),
                        "eligible_site_days": len(keys),
                        "complete_site_days": int((observed == keys.n).sum()),
                        "half_hours": keys.n.sum(),
                        "covered_half_hours": observed.sum(),
                        "coverage": observed.sum() / keys.n.sum(),
                    }
                )
        destination = out / "horizons"
        destination.mkdir(exist_ok=True)
        pd.DataFrame(records).to_csv(destination / "weather_coverage.csv", index=False)
        print(study, "weather coverage complete", flush=True)


if __name__ == "__main__":
    main()
