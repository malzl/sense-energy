"""Verify the frozen Figure 1 example and supply its interval scores to the figure agent."""

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "code/scripts/hospital_forecast_v2"))
from common import DAYS, LEADS, LEVELS, OUT, load_cases, load_panel  # noqa: E402
from score import crps13  # noqa: E402

PROFILES = ROOT / "results/experiments/clinical_review/profiles"
DEST = PROFILES / "figure_agent/framework"
WEEK = ROOT / "results/papers/clinical_forecasting/figures/fig2a_fan_data.csv"
ISSUE = pd.Timestamp("2025-10-08 16:30")
DAY = pd.Timestamp("2025-10-09")


def verify_inputs():
    cohort = json.loads((PROFILES / "cohort.json").read_text())
    assert (cohort["meters"], cohort["sites"], cohort["trusts"], cohort["regions"]) == (84, 77, 18, 6)
    assert cohort["last_metered"] == "2026-05-08" and cohort["valid"] == 4_434_289
    counts = pd.read_csv(PROFILES / "support.csv")
    for period, (first, last) in DAYS.items():
        s = counts.loc[counts.period.eq(period)]
        assert set(s.lead_day) == set(LEADS)
        assert s.start.eq(first).all() and s.end.eq(last).all()
    test = counts.loc[counts.period.eq("test") & counts.lead_day.eq(1)].iloc[0]
    assert (test.eligible_sites, test.eligible_dates, test.eligible_slots) == (77, 340, 1_199_016)
    visits = pd.read_csv(PROFILES / "activity.csv").iloc[0]
    assert (visits.unique_in_cohort, visits.paired_days, visits.test_overlap) == (23, 7856, 0)
    dates = pd.date_range("2024-05-20", "2024-06-02")
    daily = pd.read_csv(PROFILES / "activity_fortnight.csv", parse_dates=["date"])
    hh = pd.read_csv(PROFILES / "fortnight_profiles.csv", parse_dates=["date"])
    assert pd.DatetimeIndex(daily.date).equals(dates) and daily.sites.eq(15).all()
    assert daily.loc[daily.holiday, "date"].tolist() == [pd.Timestamp("2024-05-27")]
    assert np.isfinite(daily[["temperature_c", "visits", "imports"]]).all().all()
    assert pd.MultiIndex.from_frame(hh[["date", "slot"]]).equals(
        pd.MultiIndex.from_product([dates, range(48)])
    )
    assert hh.sites.eq(15).all() and np.isfinite(hh["median"]).all()
    assert dates[-1] < pd.Timestamp(DAYS["test"][0])


def example():
    week = pd.read_csv(WEEK, parse_dates=["date"]).sort_values(["date", "slot"])
    labels = [f"q{p:02d}_kwh" for p in (10, 25, 50, 75, 90)]
    visible = week.loc[week.date.eq(DAY), labels].to_numpy()
    # Locate the already illustrated case by its published fan. Never export the roster key.
    cases = load_cases(1)
    test = cases[cases.split.eq("test") & cases.eligible].reset_index(drop=True)
    forecasts = np.load(OUT / "forecasts/d01/large_c32768_none.npy", mmap_mode="r")
    assert forecasts.shape == (len(test), 48, 13)
    rows = test.index[test.day.eq(DAY)]
    levels = np.searchsorted(LEVELS, [0.1, 0.25, 0.5, 0.75, 0.9])
    diff = np.abs(forecasts[rows][:, :, levels] - visible)
    (row,) = rows[diff.max(axis=(1, 2)) <= 0.000051]  # 4 decimals in the original CSV
    case = test.loc[row]
    assert case.issue == ISSUE and int(case.observed) == 48
    q = forecasts[row].astype(float)
    assert np.isfinite(q).all() and (np.diff(q, axis=1) >= 0).all()
    panel, _ = load_panel()
    indices = case["first"] + np.arange(-3 * 48, 48)
    start = pd.to_datetime(panel["wall"][indices])
    end = pd.to_datetime(start.to_numpy() + np.timedelta64(30, "m"))
    y = panel["y"][indices, case.j].astype(float)
    assert start.equals(pd.date_range("2025-10-06", periods=192, freq="30min"))
    np.testing.assert_allclose(y, week.observed_kwh.iloc[:192], rtol=0, atol=0.000051)
    assert indices[end <= ISSUE][-1] == case["last"]
    target = start >= DAY
    assert (end <= ISSUE).sum() == 129 and target.sum() == 48
    assert (DAY - ISSUE).total_seconds() == 7.5 * 3600

    frame = pd.DataFrame({
        "date": start.strftime("%Y-%m-%d"),
        "slot": start.hour * 2 + start.minute // 30,
        "start_local": start.strftime("%H:%M"),
        "role": np.select([end <= ISSUE, target], ["history", "target"], default="gap"),
        "observed_kwh": y,
    })
    for i, p in enumerate(LEVELS):
        frame.loc[target, f"q{round(100*p):02d}_kwh"] = q[:, i]
    frame.loc[target, "crps_kwh"] = crps13(y[target], q)
    for band, lo, hi in [(50, 0.25, 0.75), (80, 0.1, 0.9)]:
        lower, upper = q[:, np.searchsorted(LEVELS, [lo, hi])].T
        inside = (lower <= y[target]) & (y[target] <= upper)
        frame.loc[target, f"inside_{band}"] = inside.astype(int)
    # Keep the forecast and clock fixed. The two temperature runs both include the calendar.
    for label, suffix in (("holiday", "flag"), ("seasonal", "tempclim"), ("weather", "temp")):
        run = np.load(OUT / f"forecasts/d01/large_c32768_{suffix}.npy", mmap_mode="r")
        assert run.shape == forecasts.shape
        comparison = run[row].astype(float)
        assert np.isfinite(comparison).all() and (np.diff(comparison, axis=1) >= 0).all()
        frame.loc[target, f"crps_{label}_kwh"] = crps13(y[target], comparison)
    frame["weather_gain_kwh"] = frame.crps_seasonal_kwh - frame.crps_weather_kwh
    return frame


def main():
    verify_inputs()
    frame = example()
    target = frame[frame.role.eq("target")]
    assert target.inside_80.sum() == 41 and target.inside_50.sum() == 27
    np.testing.assert_allclose(target.crps_kwh.mean(), 0.1126510892)
    assert target.loc[target.crps_kwh.idxmax(), "start_local"] == "10:30"
    np.testing.assert_allclose(target.weather_gain_kwh.mean(), -0.005825477912, atol=1e-10)
    DEST.mkdir(parents=True, exist_ok=True)
    frame.to_csv(DEST / "forecast_example.csv", index=False, float_format="%.14g")
    print("Verified calendar, cohorts and fan. Exported 129 history, 15 gap and 48 target intervals.")


if __name__ == "__main__":
    main()
