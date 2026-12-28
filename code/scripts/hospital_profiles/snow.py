"""Extract 00 UTC TIGGE control forecasts for lagged precipitation and humidity.

Run this file to audit the full range of issue dates. The original TIGGE headers
in weather_grib_examples.csv identify tp and sf as accumulated kg/m², equivalent
to mm of water. Snowfall is part of total precipitation. It measures the water
equivalent of falling snow, without any information about snow depth on the ground.
"""

from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.dataset as ds

ROOT = Path(__file__).resolve().parents[3]
SOURCE = ROOT / "code/data/external/weather/tigge_ens/control_forecast_sites"
OUT = ROOT / "results/experiments/clinical_review/profiles/lags"
STEPS = np.arange(0, 49, 6)
FIELDS = ("tp", "sf", "t2m", "d2m")
TOLERANCE_MM = 0.04  # Same limit as the TIGGE precipitation check in linked.py


def weather_runs(dates, roster, *, qc_path=None):
    """Return four arrays ordered by input run date, roster row and lead step.

    Dates denote 00 UTC initialisations. Steps 0, 6, ..., 48 h give instantaneous
    t2m and d2m in °C. For tp and sf, index zero is zero and each later index gives
    mm in the preceding six hours. Callers must align intervals to local time and
    select only runs available at the electricity forecast issue.
    """
    runs = pd.DatetimeIndex(pd.to_datetime(dates, utc=True))
    sites = pd.Index(roster.site)
    if not len(runs) or not runs.is_unique or runs.hasnans or not runs.equals(runs.normalize()):
        raise ValueError("Expected distinct run dates at 00 UTC")
    if not len(sites) or not sites.is_unique or sites.hasnans:
        raise ValueError("Expected distinct, nonmissing roster sites")

    files = [SOURCE / f"{month}.parquet" for month in runs.strftime("%Y-%m").unique()]
    selected = (
        (ds.field("member") == 0)
        & ds.field("run_time").isin(runs.as_unit("ms"))
        & ds.field("site_code").isin(sites)
        & ds.field("step_hours").isin(STEPS)
    )
    f = (
        ds.dataset(files, format="parquet")
        .to_table(
            columns=["run_time", "valid_time", "site_code", "step_hours", *FIELDS], filter=selected
        )
        .to_pandas()
    )
    if not ((f.valid_time - f.run_time) == pd.to_timedelta(f.step_hours, unit="h")).all():
        raise ValueError("TIGGE validity timestamps disagree with forecast steps")
    shape = (len(runs), len(sites), len(STEPS))
    ix = runs.get_indexer(f.run_time), sites.get_indexer(f.site_code), f.step_hours.to_numpy() // 6
    counts = np.bincount(np.ravel_multi_index(ix, shape), minlength=np.prod(shape))
    if not (counts == 1).all():
        raise ValueError(f"TIGGE gaps {(counts == 0).sum()}, duplicate cells {(counts > 1).sum()}")

    result, audit = {}, []
    for field in FIELDS:
        raw = np.empty(shape, dtype=np.float64)
        raw[ix] = f[field].to_numpy()
        if not np.isfinite(raw).all():
            raise ValueError(f"Nonfinite TIGGE values in {field}")
        accumulated = field in ("tp", "sf")
        if accumulated:
            if (raw[:, :, 0] != 0).any() or raw.max() > 1e6:
                raise ValueError(f"Invalid TIGGE accumulations in {field}")
            # Separately packed cumulative fields can reverse slightly at dry steps.
            # Difference only within one site and run. Reject larger reversals.
            x = np.diff(raw, axis=2)
            if x.min() < -TOLERANCE_MM:
                raise ValueError(f"Excessive {field} reversal of {x.min()} mm")
            value = np.zeros_like(raw)
            value[:, :, 1:] = np.maximum(0, x)
        else:
            if raw.min() <= 180 or raw.max() >= 350:
                raise ValueError(f"Unexpected Kelvin values in {field}")
            x = value = raw - 273.15
        result[field] = value
        audit.append(
            dict(
                field=field,
                unit="mm per 6 h" if accumulated else "deg C",
                first_run_utc=runs.min(),
                last_run_utc=runs.max(),
                runs=len(runs),
                sites=len(sites),
                steps=len(STEPS),
                missing_steps=(counts == 0).sum(),
                finite_values=np.isfinite(value).sum(),
                min_before_clipping=x.min(),
                maximum=x.max(),
                intervals=x.size if accumulated else None,
                negative_increments_clipped=(x < 0).sum() if accumulated else None,
                reversal_limit_mm=TOLERANCE_MM if accumulated else None,
            )
        )
    if qc_path is not None:
        Path(qc_path).parent.mkdir(exist_ok=True, parents=True)
        pd.DataFrame(audit).to_csv(qc_path, index=False, float_format="%.10g")
    return result


if __name__ == "__main__":
    roster = pd.read_csv(ROOT / "results/experiments/hospital_forecast_v2/roster.csv").sort_values(
        "j"
    )
    weather_runs(
        pd.date_range("2023-05-25", "2026-05-07"),
        roster,
        qc_path=OUT / "snow_qc.csv",
    )
