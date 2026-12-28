"""Extract the checked seven-day example for Fig. 1c (and the verification glyph in 1d).

    .venv/bin/python results/experiments/clinical_review/profiles/figure_agent/framework/figure1_v2/example_week.py

Case (brief ``../README.md``, section c): the anonymous inpatient site of the original Fig. 1
example, Chronos-3 Large with this site's meter history alone, one issue at 16:30 local time on
Monday 6 October 2025, forecasting the 336 half-hours of Tuesday 7 to Monday 13 October.

1. Find the site as ``framework_inputs.example`` does: match the published fan for Thursday
   9 October against the day-ahead archive. The site index stays in memory.
2. Select the row of ``native_aggregates.sample(8)`` with that site and issue, keep its zero-based
   row index, read the 64-row chunk ``profiles/native/private/step8/<first row>.npz`` and check
   its stored (last, j) pair, as ``native_scores.collect`` does.
3. ``slots`` for that row: 336 x 103 finite, ordered quantiles from the first target interval
   (local midnight; the 15 intervals before midnight are not stored).
4. Observations from the panel on the local clock, from 00:00 on Saturday 4 October (history)
   through the last target interval.

Writes only anonymous values to ``data/`` (no site, trust, roster key, raw panel or cache):
- ``example_week.csv``: start of each local half-hour, role (history, gap, target), observed kWh,
  the 10th, 25th, 50th, 75th and 90th percentiles and the CRPS from all 103 levels (targets);
- ``verification_halfhour.csv``: the 103 levels and quantiles of one target half-hour and its
  observation, for the distribution glyph in 1d.
The 103 levels stay the forecast; the CSV carries the five levels that are drawn.
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[6]
for sub in ("code/scripts/hospital_forecast_v2", "code/scripts/hospital_profiles"):
    sys.path.insert(0, str(ROOT / sub))

from common import LEVELS, OUT, load_cases, load_panel  # noqa: E402
from native_aggregates import CACHE, sample  # noqa: E402
from score import crps13  # noqa: E402

FRAMEWORK = HERE.parent
DATA = HERE / "data"
ISSUE = pd.Timestamp("2025-10-06 16:30")
FIRST_TARGET = pd.Timestamp("2025-10-07 00:00")
SHOW_FROM = pd.Timestamp("2025-10-04 00:00")  # Saturday: history shown
OLD_DAY = pd.Timestamp("2025-10-09")
DRAWN = (0.10, 0.25, 0.50, 0.75, 0.90)
GLYPH_TIME = "2025-10-07 10:30"  # target half-hour drawn as a distribution in 1d


def site_index() -> int:
    """Site of the published example (``framework_inputs.example``), by its fan."""
    old = pd.read_csv(FRAMEWORK / "forecast_example.csv")
    visible = old.loc[old.role.eq("target"), [f"q{p}_kwh" for p in (10, 25, 50, 75, 90)]].to_numpy()
    cases = load_cases(1)
    test = cases[cases.split.eq("test") & cases.eligible].reset_index(drop=True)
    forecasts = np.load(OUT / "forecasts/d01/large_c32768_none.npy", mmap_mode="r")
    rows = test.index[test.day.eq(OLD_DAY)]
    levels = np.searchsorted(LEVELS, [0.1, 0.25, 0.5, 0.75, 0.9])
    diff = np.abs(forecasts[rows][:, :, levels] - visible)
    (row,) = rows[diff.max(axis=(1, 2)) <= 0.000051]
    return int(test.loc[row, "j"])


def native_case(j: int):
    c = sample(8)
    hits = np.flatnonzero(c.j.eq(j).to_numpy() & c.issue.eq(ISSUE).to_numpy())
    assert len(hits) == 1, f"expected one cached case, found {len(hits)}"
    row = int(hits[0])
    start = row // 64 * 64
    with np.load(CACHE / "step8" / f"{start:06d}.npz") as f:
        np.testing.assert_array_equal(c.iloc[start : start + 64][["last", "j"]], f["keys"])
        levels = f["quantiles"].astype(float)
        slots = f["slots"][row - start].astype(float)
    case = c.iloc[row]
    assert slots.shape == (336, 103) and np.isfinite(slots).all()
    assert (np.diff(slots, axis=1) >= 0).all() and len(levels) == 103 and levels[51] == 0.5
    return case, levels, slots


def main():
    j = site_index()
    case, levels, slots = native_case(j)
    assert case["first"] - case["last"] == 16  # 15 gap intervals between issue and midnight
    panel, _ = load_panel()
    wall = pd.to_datetime(panel["wall"])
    first_shown = int(wall.get_indexer([SHOW_FROM])[0])
    assert first_shown >= 0
    idx = np.arange(first_shown, case["first"] + 336)
    start = pd.DatetimeIndex(wall[idx])
    assert start.equals(pd.date_range(SHOW_FROM, periods=len(idx), freq="30min")), "clock change"
    y = panel["y"][idx, j].astype(float)
    end = start + pd.Timedelta(30, unit="min")
    role = np.select([end <= ISSUE, start >= FIRST_TARGET], ["history", "target"], "gap")
    assert idx[end <= ISSUE][-1] == case["last"] and idx[start == FIRST_TARGET][0] == case["first"]
    assert (role == "gap").sum() == 15 and (role == "target").sum() == 336
    assert (FIRST_TARGET - ISSUE).total_seconds() == 7.5 * 3600
    hist = role == "history"
    assert np.isfinite(y[hist][-96:]).all(), "the 96 intervals before issue must be complete"
    assert np.isfinite(y[role != "history"]).all(), "gap and target must be complete"

    target = role == "target"
    frame = pd.DataFrame(
        {
            "start_local": start.strftime("%Y-%m-%d %H:%M"),
            "role": role,
            "observed_kwh": y,
        }
    )
    for p in DRAWN:
        k = int(np.flatnonzero(np.isclose(levels, p))[0])
        frame.loc[target, f"q{round(100 * p):02d}_kwh"] = slots[:, k]
    frame.loc[target, "crps103_kwh"] = crps13(y[target], slots, levels)
    lo, hi = (int(np.flatnonzero(np.isclose(levels, p))[0]) for p in (0.1, 0.9))
    inside = (slots[:, lo] <= y[target]) & (y[target] <= slots[:, hi])
    frame.loc[target, "inside_80"] = inside.astype(int)

    g = int(np.flatnonzero(frame.loc[target, "start_local"].eq(GLYPH_TIME).to_numpy())[0])
    glyph = pd.DataFrame({"level": levels, "quantile_kwh": slots[g]}).assign(
        start_local=GLYPH_TIME, observed_kwh=y[target][g]
    )
    DATA.mkdir(exist_ok=True)
    frame.to_csv(DATA / "example_week.csv", index=False, float_format="%.6g")
    glyph.to_csv(DATA / "verification_halfhour.csv", index=False, float_format="%.6g")
    t = frame[target]
    print(
        f"history {hist.sum()} (complete {np.isfinite(y[hist]).sum()}), gap 15, target 336; "
        f"inside 80%: {int(t.inside_80.sum())}/336; mean CRPS {t.crps103_kwh.mean():.4f} kWh; "
        f"max observed {np.nanmax(y):.2f}, max q90 {t.q90_kwh.max():.2f}"
    )


if __name__ == "__main__":
    main()
