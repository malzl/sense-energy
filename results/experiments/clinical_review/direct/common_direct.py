"""Reproduce the exact published site-day mask for one-day peak forecasts."""

import sys
from datetime import timedelta
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
PAPER = ROOT / "results/papers/clinical_forecasting"
V2 = ROOT / "results/experiments/hospital_forecast_v2"
sys.path.insert(0, str(ROOT / "code/scripts/hospital_forecast_v2"))
sys.path.insert(0, str(PAPER / "hierarchy"))
from _paths import TAU, interpolate, score  # noqa: E402, F401
from foundation import LEVELS, snapshot  # noqa: E402, F401


def panel():
    c = pd.read_parquet(V2 / "cases/d01.parquet")
    assert (c["first"] - c["last"] == 16).all()
    assert c.issue.eq(c.day - timedelta(hours=7, minutes=30)).all()
    c["d"] = c["first"] // 48
    assert (c.d * 48 == c["first"]).all()
    test = c[c.eligible & c.split.eq("test")].reset_index(names="source")
    test["validpeak"] = False
    test["slotday"] = (test.day - pd.Timestamp("2025-06-01")).dt.days
    for j in range(77):
        g = test[(test.j == j) & ~test.clock_change & test.observed.eq(48)].sort_values("day")
        end = np.searchsorted(g.d, g.d - 2, side="right")
        test.loc[g.index[end >= 28], "validpeak"] = True
    sub = test[test.validpeak]
    assert (len(sub), sub.j.nunique(), sub.slotday.nunique()) == (21240, 77, 311)
    assert not sub.duplicated(["j", "d"]).any()
    return c, test, sub


def history():
    with np.load(V2 / "panel.npz") as z:
        daily = z["hist"].reshape(-1, 48, 77).max(1)
        first = np.argmax(np.isfinite(z["y"]), axis=0) // 48
    return daily, first
