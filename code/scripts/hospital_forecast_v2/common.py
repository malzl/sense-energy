"""Shared constants and loaders for the rebuilt (v2) hospital forecasting benchmark.

The v2 rebuild follows the dated protocol in results/experiments/hospital_forecast_v2/protocol.html.
Changes against the archived benchmark (results/experiments/hospital_forecast/main):

* Clock. Stored meter stamps carry a UTC label but hold the Europe/London wall clock (spring-forward
  nights hold interpolated readings at stored 01:00 and 01:30; see drivers/rhythm/common.py). Every
  local day is the 48 stored slots of one label date. The 16:30 issue reads the slot labelled 16:00.
  External UTC data (weather) are joined through the true UTC instant of each wall-clock slot.
* Supply. One of the two meter identifiers with identical readings at one site is dropped.
* Screens. Active-meter coverage and outlier thresholds use data before the test period only.
* Dates. Every target day of the test year is scored at every lead (own-origin eligibility), and
  the common panel across leads is kept as a secondary set. Clock-change days are not scored.
"""

import os

for _name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_name, "1")

import sys  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = Path(__file__).resolve().parents[3]
DATA = ROOT / "code/data"
OUT = ROOT / "results/experiments/hospital_forecast_v2"
ARCHIVE = ROOT / "results/experiments/hospital_forecast/main"
sys.path.append(str(ROOT / "code/src"))
sys.path.append(str(ROOT / "code/scripts/hospital_forecast"))
sys.path.append(str(ROOT / "code/scripts/research_scope"))

TZ = "Europe/London"
LEADS = (1, 2, 7, 14)
ISSUE_SLOT = 32  # the slot labelled 16:00 (16:00-16:30) is the last reading at a 16:30 issue
DAYS = {
    "train": ("2023-06-01", "2025-03-30"),
    "validation": ("2025-04-01", "2025-05-30"),
    "test": ("2025-06-01", "2026-05-08"),
}
PRETEST_END = "2025-05-31"  # screens and fixed score scales use readings up to this local date
LEVELS = np.array([0.05, 0.1, 0.2, 0.25, 0.3, 0.4, 0.5, 0.6, 0.7, 0.75, 0.8, 0.9, 0.95])
WIS_LEVELS = np.array([0.05, 0.1, 0.25, 0.5, 0.75, 0.9, 0.95])
WIS_INDEX = np.searchsorted(LEVELS, WIS_LEVELS)
assert np.allclose(LEVELS[WIS_INDEX], WIS_LEVELS)
MEDIAN = int(np.flatnonzero(LEVELS == 0.5)[0])
SEED = 20261213
NONCLINICAL = {"Healthcare administration", "Healthcare Support Facility", "Unoccupied"}
INPATIENT = {
    "General acute hospital",
    "Community hospital (with inpatient beds)",
    "Mental Health (including Specialist services)",
    "Mental Health and Learning Disabilities",
    "Other inpatient",
    "Specialist hospital (acute only)",
    "Mixed service hospital",
}
ACUTE = {"General acute hospital", "Specialist hospital (acute only)"}
# Spring-forward and autumn fall-back dates in the record (local calendar).
CLOCK_CHANGES = pd.to_datetime(
    [
        "2023-03-26",
        "2023-10-29",
        "2024-03-31",
        "2024-10-27",
        "2025-03-30",
        "2025-10-26",
        "2026-03-29",
    ]
)


def bank_holidays():
    """England and Wales bank holidays (weekday dates, as published on gov.uk)."""
    from sense_energy.experiments.features import _holiday_set

    days = pd.DatetimeIndex(sorted(pd.to_datetime(list(_holiday_set(range(2022, 2028))))))
    return days[days.dayofweek < 5]


def true_utc(wall_ns):
    """True UTC instant (ns) of each wall-clock slot; the missing spring hour maps forward."""
    wall = pd.DatetimeIndex(pd.to_datetime(wall_ns, unit="ns"))
    local = wall.tz_localize(TZ, ambiguous=np.ones(len(wall), bool), nonexistent="shift_forward")
    return local.tz_convert("UTC").tz_localize(None).asi8


def load_panel():
    with np.load(OUT / "panel.npz") as f:
        a = {k: f[k] for k in f.files}
    roster = pd.read_csv(OUT / "roster.csv")
    return a, roster


def load_cases(lead):
    return pd.read_parquet(OUT / "cases" / f"d{lead:02d}.parquet")


def target_index(cases):
    """Panel row of each of the 48 target slots of a case."""
    return cases["first"].to_numpy()[:, None] + np.arange(48)


def forecast_path(model, lead):
    path = OUT / "forecasts" / f"d{lead:02d}"
    path.mkdir(parents=True, exist_ok=True)
    return path / f"{model}.npy"


def save_forecast(model, lead, q):
    q = np.asarray(q, dtype="float32")
    if q.ndim != 3 or q.shape[1:] != (48, len(LEVELS)):
        raise ValueError(f"{model}: expected (cases, 48, 13), got {q.shape}")
    if not np.isfinite(q).all():
        raise ValueError(f"{model}: non-finite forecasts")
    q = np.maximum(np.sort(q, axis=-1), 0)
    path = forecast_path(model, lead)
    tmp = path.with_suffix(".tmp.npy")
    np.save(tmp, q)
    tmp.replace(path)
