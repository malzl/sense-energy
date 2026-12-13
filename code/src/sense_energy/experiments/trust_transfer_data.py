"""Prospective site enrollment and half-hourly settlement data for whole-trust transfer.

Consumption is grid import in kWh per half hour. Use twice this value for average
kW over the interval. Only positive type-1 electricity readings enter this panel.
No completed-series outlier threshold, interpolated value, supplier estimate or
other forward-looking repair is used. Event time is known, vintage time is not.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import timedelta
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.dataset as ds

from ..config import DATA_DIR, LOCAL_TZ, REPORTS_DIR
from ..data.loaders import SOURCE_GLOB

WINDOWS = (2, 6, 12)
HALF_HOUR = timedelta(minutes=30)


@dataclass
class TransferPanel:
    actual: pd.DataFrame  # UTC period start x enrolled site; kWh, missing = NaN
    cohort: pd.DataFrame  # all 134 candidate sites, indexed by site_code
    meters: pd.DataFrame  # constituent roster and coverage at enrollment


@dataclass
class TransferOrigin:
    target_day: pd.Timestamp  # local calendar date, timezone-naive
    issue_time: pd.Timestamp  # UTC time of the decision
    history_start: dict[int, int]  # inclusive row position by weeks
    history_stop: int  # exclusive; last input interval ends at the issue time
    target_pos: np.ndarray


def transfer_origins(
    index: pd.DatetimeIndex, start: str, end: str, stride_days: int = 5
) -> list[TransferOrigin]:
    """Day-ahead decisions at 16:30 local D−1 on inclusive target dates.

    Each history starts at the same local clock time the requested number
    of weeks earlier. Skip dates whose full history or target grid is absent.
    """
    if stride_days < 1:
        raise ValueError("stride_days must be positive")
    if index.empty or index.tz is None or index.has_duplicates or not index.is_monotonic_increasing:
        raise ValueError("expected a nonempty sorted, unique, timezone-aware half-hourly grid")
    if not (index[1:] - index[:-1] == HALF_HOUR).all():
        raise ValueError("missing or irregular half-hours on the grid")
    origins = []
    for day in pd.date_range(start, end, freq=f"{stride_days}D"):
        midnight = day.tz_localize(LOCAL_TZ)
        next_midnight = (day + pd.DateOffset(days=1)).tz_localize(LOCAL_TZ)
        issue = (day - pd.DateOffset(days=1) + timedelta(hours=16, minutes=30)).tz_localize(
            LOCAL_TZ
        )
        starts = {w: issue - pd.DateOffset(weeks=w) for w in WINDOWS}
        if min(starts.values()) < index[0] or next_midnight > index[-1] + HALF_HOUR:
            continue
        positions = np.arange(index.searchsorted(midnight), index.searchsorted(next_midnight))
        origins.append(
            TransferOrigin(
                day,
                issue.tz_convert("UTC"),
                {w: int(index.searchsorted(t)) for w, t in starts.items()},
                int(index.searchsorted(issue)),
                positions,
            )
        )
    return origins


def _actual_meters(data_dir: Path, grid: pd.DatetimeIndex, mapping: pd.Series) -> pd.DataFrame:
    """Read raw type-1 rows in file order, keeping the final record at repeated meter/period."""
    paths = sorted((data_dir / "raw").glob(SOURCE_GLOB)) or sorted(
        (data_dir / "external").glob(SOURCE_GLOB)
    )
    if not paths:
        raise FileNotFoundError(f"No NHS source parquet matching {SOURCE_GLOB} in {data_dir}")
    source = ds.dataset(paths[-1], format="parquet")
    selected = (ds.field("reading_type") == "1") & (ds.field("energy_type") == "elec")
    selected &= ds.field("mpxn").isin(mapping.index.tolist())
    values = np.full((len(grid), len(mapping)), np.nan, dtype=np.float64)
    scanner = source.scanner(
        filter=selected,
        columns=["mpxn", "site_code", "datetime", "consumption"],
        batch_size=131072,
        use_threads=False,
    )
    for batch in scanner.to_batches():
        readings = batch.to_pandas().drop_duplicates(["mpxn", "datetime"], keep="last")
        if not readings.site_code.eq(readings.mpxn.map(mapping)).all():
            raise ValueError("meter changed site in the source; a time-varying mapping is required")
        time = grid.get_indexer(readings.datetime)
        if (time < 0).any():
            raise ValueError("source actuals outside the processed timestamp grid")
        meters = mapping.index.get_indexer(readings.mpxn)
        kwh = readings.consumption.to_numpy()
        values[time, meters] = np.where(np.isfinite(kwh) & (kwh > 0), kwh, np.nan)
    return pd.DataFrame(values, index=grid, columns=mapping.index)


def _enroll(
    actual: pd.DataFrame,
    mapping: pd.Series,
    cohort: pd.DataFrame,
    origin: TransferOrigin,
    min_site_coverage: float,
    min_meter_coverage: float,
) -> TransferPanel:
    """Freeze the meter set and site eligibility before inspecting evaluation labels."""
    context = slice(origin.history_start[2], origin.history_stop)
    coverage = actual.iloc[context].notna().mean()
    meters = mapping.rename("site_code").to_frame()
    meters.index.name = "mpxn"
    meters["enrollment_coverage"] = coverage
    meters["active"] = coverage.gt(0) & coverage.ge(min_meter_coverage)
    active = meters[meters.active]
    cohort = cohort.copy()
    cohort["candidate_meters"] = (
        meters.groupby("site_code").size().reindex(cohort.index, fill_value=0)
    )
    cohort["active_meters"] = active.groupby("site_code").size().reindex(cohort.index, fill_value=0)
    result = {}
    for site, members in active.groupby("site_code"):
        result[site] = actual[members.index].sum(axis=1, min_count=len(members))
    site_values = pd.DataFrame(result, index=actual.index).reindex(columns=cohort.index)
    cohort["enrollment_coverage"] = site_values.iloc[context].notna().mean()
    cohort["enrolled"] = cohort.active_meters.gt(0) & cohort.enrollment_coverage.ge(
        min_site_coverage
    )
    cohort["enrollment_status"] = np.select(
        [cohort.active_meters.eq(0), ~cohort.enrolled],
        ["no_active_meter", "insufficient_actual_coverage"],
        default="enrolled",
    )
    return TransferPanel(site_values.loc[:, cohort.enrolled], cohort, meters)


def load_transfer_panel(
    data_dir: Path = DATA_DIR,
    enrollment_day: str = "2025-01-01",
    min_site_coverage: float = 0.85,
    min_meter_coverage: float = 0.10,
    reports_dir: Path = REPORTS_DIR,
) -> TransferPanel:
    """Form a fixed roster using only the two weeks before the first issue.

    The source meter-to-site mapping and candidate site register define the
    sampling frame. A site remains missing when any enrolled meter is absent.
    Prior PoC membership and estate attributes are descriptive stratifiers.
    """
    processed = data_dir / "processed/elec"
    metadata = (
        pd.read_parquet(
            processed / "site/series_index.parquet",
            columns=[
                "series_id",
                "trust_id",
                "organisation_type",
                "commissioning_region",
                "site_use_type",
            ],
        )
        .rename(columns={"series_id": "site_code", "site_use_type": "site_use"})
        .set_index("site_code")
    )
    metadata["site_use"] = metadata.site_use.fillna("unknown")
    eric = pd.read_parquet(
        data_dir / "interim/eric_2023_24_site.parquet", columns=["site_code", "chp_units"]
    )
    metadata["chp"] = (
        eric.drop_duplicates("site_code")
        .set_index("site_code")
        .chp_units.astype("Float64")
        .gt(0)
        .reindex(metadata.index)
    )
    flags = pd.read_parquet(
        data_dir / "interim/site_coverage_flags.parquet", columns=["site_code", "coverage_flag"]
    )
    metadata["coverage_flag"] = flags.set_index("site_code").coverage_flag.reindex(metadata.index)
    previous = pd.read_csv(reports_dir / "poc/scores_per_site.csv", usecols=["model", "site_code"])
    metadata["in_poc"] = metadata.index.isin(
        previous.loc[previous.model == "seasonal_naive", "site_code"]
    )
    mapping = (
        pd.read_parquet(
            processed / "meter/series_index.parquet", columns=["series_id", "site_code"]
        )
        .set_index("series_id")
        .site_code
    )
    if mapping.index.has_duplicates or not mapping.isin(metadata.index).all():
        raise ValueError(
            "candidate meter-to-site register must be unique and align with the site register"
        )
    grid = pd.DatetimeIndex(pd.read_parquet(processed / "site/wide_raw.parquet", columns=[]).index)
    origin = transfer_origins(grid, enrollment_day, enrollment_day)
    if not origin:
        raise ValueError("enrollment date outside the supported history and target grid")
    return _enroll(
        _actual_meters(data_dir, grid, mapping),
        mapping,
        metadata,
        origin[0],
        min_site_coverage,
        min_meter_coverage,
    )


def case_eligibility(
    panel: TransferPanel,
    origins: list[TransferOrigin],
    weeks: tuple[int, ...] = WINDOWS,
    min_coverage: float = 0.8,
) -> pd.DataFrame:
    """Select site-days from pre-issue observations only, on all requested windows."""
    if not weeks or not set(weeks).issubset(WINDOWS):
        raise ValueError(f"weeks must be a nonempty subset of {WINDOWS}")
    present = panel.actual.notna().to_numpy()
    coverage_ok = []
    for origin in origins:
        keep = np.ones(present.shape[1], dtype=bool)
        for w in weeks:
            block = present[origin.history_start[w] : origin.history_stop]
            keep &= block.mean(axis=0) >= min_coverage
        coverage_ok.append(keep)
    return pd.DataFrame(
        coverage_ok,
        index=pd.DatetimeIndex([o.target_day for o in origins], name="target_day"),
        columns=panel.actual.columns,
        dtype=bool,
    )
