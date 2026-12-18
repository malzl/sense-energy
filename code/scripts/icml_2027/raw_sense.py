"""Rebuild the clinical electricity panel from the original SENSE delivery in memory.

The source's UTC labels encode local wall time. Every stored day has 48 slots,
including clock changes. The caller excludes those days when defining cases.
No site or trust identifiers are written to disk.
"""

from __future__ import annotations

import hashlib
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

RAW = (
    Path(__file__).resolve().parents[2]
    / "data/external/energy_systems_catapult.nhs_energy_consumption.nhs_trust_consumption_data.parquet"
)
RAW_SHA256 = "b5938864704418743b102dc0393745dda724c73af7cb919d99b4da20b5de4418"
# Historical y in time-major, then roster order, including all missing slots.
PANEL_SHA256 = "e3dcfd3d73f40fcef06c84c961df2a7b61a6938979f625c334f672b54c079a2a"
NONCLINICAL = {"Healthcare administration", "Healthcare Support Facility", "Unoccupied"}


def _read_meters(path: Path):
    with path.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != RAW_SHA256:
            raise ValueError("SENSE delivery does not match TEST_LOCK.md")

    attributes = ["mpxn", "site_code", "site_use_type", "organisation_name"]
    table = pq.read_table(
        path,
        columns=["datetime", "consumption", "reading_type", *attributes],
        filters=[("energy_type", "=", "elec"), ("reading_type", "in", ["1", "2", "3"])],
        read_dictionary=["reading_type", *attributes],
    )
    readings = table.to_pandas()
    del table
    meta = readings.drop_duplicates("mpxn")[attributes].astype(object)
    meta = meta.set_index("mpxn").sort_index()
    clinical = meta.site_use_type.notna() & ~meta.site_use_type.isin(NONCLINICAL)
    meta = meta[clinical & ~meta.site_code.str.contains("Unknown", regex=False)]
    wall = pd.date_range(readings.datetime.min(), readings.datetime.max(), freq="30min")
    values = np.full((len(wall), len(meta)), np.nan)
    actual = np.zeros(values.shape, dtype=bool)

    # Last row within type wins. Write in reverse priority so an actual
    # supersedes an estimate even when the actual is an exact zero.
    readings = readings.drop_duplicates(["mpxn", "datetime", "reading_type"], keep="last")
    col = meta.index.get_indexer(readings.mpxn)
    row = wall.get_indexer(readings.datetime)
    if (row < 0).any():
        raise ValueError("Off-grid electricity timestamp")
    for kind in ("3", "2", "1"):
        keep = (col >= 0) & readings.reading_type.eq(kind).to_numpy()
        coords = row[keep], col[keep]
        values[coords] = readings.consumption.to_numpy()[keep]
        actual[coords] = kind == "1"
    values[values == 0] = np.nan
    return wall.tz_localize(None).as_unit("ns"), meta, values, actual


def _members(ref, meters):
    """Apply the historical activity and duplicate-meter screens within one site."""
    active = [i for i in meters if np.isfinite(ref[:, i]).mean() >= 0.10]
    if not active:
        active = [i for i in meters if np.isfinite(ref[:, i]).any()]
    dropped = set()
    for i, j in combinations(active, 2):
        a, b = ref[:, i], ref[:, j]
        both = np.isfinite(a) & np.isfinite(b)
        if both.sum() >= 1000 and (a[both] == b[both]).mean() >= 0.99:
            dropped.add(j)
    return [i for i in active if i not in dropped]


def _outliers(values, ref):
    obs = ref[np.isfinite(ref)]
    if len(obs) == 0 or (median := np.median(obs)) <= 0:
        return np.zeros(values.shape, dtype=bool)
    mad = max(np.median(np.abs(obs - median)), 0.05 * median, 0.1)
    p995 = np.quantile(obs, 0.995)
    return (0.6745 * (values - median) / mad > 10) & (values > 5 * median) & (values > 3 * p995)


def load(path: Path = RAW) -> tuple[pd.DatetimeIndex, np.ndarray, pd.DataFrame]:
    """Return naive days, float32 kWh [day, site, slot] with NaNs, and the private roster."""
    wall, meta, values, actual = _read_meters(Path(path))
    # Estimates and linear fills (up to four slots per interior gap) affect
    # the historical screens only. All outcomes require original readings.
    # Fit every screen per meter/site through 30 May, before the first issue.
    before = wall < "2025-05-31"
    train = (wall >= "2023-06-01") & (wall < "2025-03-31")
    ref = pd.DataFrame(values[before]).interpolate(limit=4, limit_area="inside").to_numpy()
    values[~actual] = np.nan
    roster, totals = [], []
    for site, meters in meta.groupby("site_code", sort=True).indices.items():
        members = _members(ref, meters)
        if not members:
            continue
        for i in members:
            values[_outliers(values[:, i], ref[:, i]), i] = np.nan
        # A sum is missing if any member is missing. Strict coverage implies
        # the same lower bound on coverage including estimated readings.
        total = values[:, members].sum(axis=1)
        sample = total[train]
        if np.isfinite(sample).mean() < 0.85 or np.nanmedian(sample) <= 0:
            continue
        roster.append((len(roster), site, meta.organisation_name.iloc[members[0]]))
        totals.append(total)
    roster = pd.DataFrame(roster, columns=["j", "site", "trust"])
    if len(roster) != 77 or roster.trust.nunique() != 18:
        raise ValueError("Unexpected clinical roster size")
    y = np.column_stack(totals).astype("<f4")
    y[y < 0] = np.nan
    if hashlib.sha256(y).hexdigest() != PANEL_SHA256:
        raise ValueError("Reconstructed readings differ from the historical SENSE panel")
    return wall[::48], y.reshape(-1, 48, len(roster)).swapaxes(1, 2), roster
