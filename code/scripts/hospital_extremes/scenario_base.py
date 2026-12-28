"""Shared inputs for the weather scenarios: panel, realised weather in forecast format, periods.

The scenarios change only the weather forecast that a model receives for the seven days after the
time of issue. Meter readings, the calendar and all past weather stay as they were. Estimation,
validation and test periods are those of the forecast comparison (hospital_rolling/grid.py).
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
sys.dont_write_bytecode = True
sys.path.insert(0, str(ROOT / "code/scripts/hospital_rolling"))

from grid import HALF, PANEL, PRIV, load  # noqa: E402, F401 (PRIV is used by other modules)

HOME = ROOT / "results/experiments/clinical_review/profiles/scenarios"
PRIVATE = HOME / "private"
RAM = Path("/dev/shm/sense-extremes-1018")
ERA5 = ROOT / "code/data/interim/weather_reanalysis.parquet"
GROUPS = ["Acute hospitals", "Other inpatient sites", "Other clinical sites"]
HOURS = 336


def panel():
    a = load("main")
    r = pd.read_csv(PANEL / "roster.csv").sort_values("j")
    a["site"] = r.site.to_numpy()
    a["slotutc"] = (a["utc"] - a["wall"][0]) // HALF
    a["runs"] = (a["slotutc"] - 16) // 48
    return a


def era5(a, first="2022-12-01", last="2026-06-01"):
    """Hourly realised temperature (deg C) and irradiance (W/m2, mean of the hour before) by site."""
    f = PRIVATE / "era5_sites.npz"
    if not f.exists():
        t = pd.read_parquet(
            ERA5,
            columns=["site_code", "datetime", "t2m", "ssrd"],
            filters=[("site_code", "in", list(a["site"]))],
        )
        hours = pd.date_range(first, last, freq="h", tz="UTC", inclusive="left")
        out = {}
        for k in ["t2m", "ssrd"]:
            w = t.pivot(index="datetime", columns="site_code", values=k).reindex(hours)[
                list(a["site"])
            ]
            out[k] = w.to_numpy("f")
        np.savez(f, t=out["t2m"] - 273.15, sun=out["ssrd"] / 3600, start=hours[0].value)
    with np.load(f) as z:
        return z["t"], z["sun"], int(z["start"])


def realised(a, shape):
    """Realised temperature and irradiance in the layout [run, site, six-hourly step] of the forecasts."""
    t, sun, start = era5(a)
    runs, n, steps = shape
    # Run r is the 00 UTC run of panel day r.
    first = (a["wall"][0] - start) // (2 * HALF)
    h = first + 24 * np.arange(runs)[:, None] + 6 * np.arange(steps)
    ok = h < len(t)
    h = np.minimum(h, len(t) - 1)
    temp = np.where(ok[:, :, None], t[h], np.nan).transpose(0, 2, 1)
    six = np.stack([sun[np.maximum(h - k, 0)] for k in range(6)]).mean(0)
    six = np.where(ok[:, :, None], six, np.nan).transpose(0, 2, 1)
    return temp.astype("f"), six.astype("f")


FOUR = ["Acute, without CHP", "Acute, with CHP", "Other inpatient", "Other clinical"]


def four(a):
    """Acute hospitals apart by combined heat and power (CHP), because the meters read grid demand."""
    return np.where(a["service"] == 0, np.where(a["chp"] > 0, 1, 0), a["service"] + 1)
