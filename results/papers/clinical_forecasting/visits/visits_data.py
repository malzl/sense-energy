"""Aggregate visit and import profiles for the uniquely linked clinical sites in 2024.

Use only the original v2 half-hours and the expanded NHS polygon archive. The older 31-site
roster is an overlap check. This script writes summary data, never site codes or raw values.
Run visits_week.py and visits_month.py after this script. See README.md for the licence credit.
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
EXPERIMENTS = ROOT / "results/experiments"
PANEL = EXPERIMENTS / "hospital_forecast_v2"
sys.path.insert(0, str(ROOT / "code/scripts/research_scope"))
sys.path.insert(0, str(ROOT / "code/src"))

from updated_mobility import source  # noqa: E402

from sense_energy.data.mobility import ATTRIBUTION  # noqa: E402


def paired_days():
    counts, _, joined, unique = source()
    roster = pd.read_csv(PANEL / "roster.csv").sort_values("j")
    old = pd.read_csv(EXPERIMENTS / "hospital_forecast/mobility/roster.csv")
    use = roster[roster.site.isin(unique.index)]
    assert len(roster) == 77 and roster.j.tolist() == list(range(77))
    assert len(old) == 31 and set(use.site) == set(old.site) & set(roster.site)
    assert (len(use), use.trust.str.strip().nunique()) == (23, 11)
    assert (
        counts.shape[1],
        len(joined),
        len(unique),
        roster.site.isin(joined.site_code).sum(),
    ) == (625, 56, 47, 27)
    visits = counts[unique.loc[use.site].to_numpy()].to_numpy(dtype=float)
    assert np.isfinite(visits).all() and (visits > 0).all()
    with np.load(PANEL / "panel.npz") as f:
        days = pd.DatetimeIndex(f["day"][::48])
        keep = days.year == 2024
        assert np.array_equal(f["slot"], np.tile(np.arange(48), len(days)))
        days = days[keep]
        assert days.equals(counts.index)
        holiday = f["holiday"][::48][keep].astype(bool)
        change = f["clock_change"][::48][keep].astype(bool)
        readings = f["y"].reshape(-1, 48, len(roster))[keep][:, :, use.j].astype(float)
    assert (len(days), holiday.sum(), change.sum()) == (366, 8, 2)
    assert not (holiday & (days.weekday >= 5)).any()
    # Missing readings invalidate the daily sum and exclude both quantities.
    kwh = readings.sum(axis=1)
    valid = np.isfinite(kwh) & ~change[:, None]
    assert valid.sum() == 7856
    paired = np.where(valid[:, :, None], np.stack([visits, kwh], axis=2), np.nan)
    return days, holiday, change, paired, visits


def mean(x):
    n = np.isfinite(x).sum(axis=0)
    return np.divide(np.nansum(x, axis=0), n, out=np.full(n.shape, np.nan), where=n > 0)


def summarise(paired, mask, scale, label):
    values = 100 * mean(paired[mask]) / scale
    seen = np.isfinite(paired[mask, :, 0])
    assert np.array_equal(seen, np.isfinite(paired[mask, :, 1]))
    a, b = np.nanpercentile(values, [25, 50, 75], axis=0).T
    return dict(
        period=label,
        sites=int(seen.any(axis=0).sum()),
        dates=int(seen.any(axis=1).sum()),
        site_days=int(seen.sum()),
        visits_p25_pct=a[0],
        visits_median_pct=a[1],
        visits_p75_pct=a[2],
        import_p25_pct=b[0],
        import_median_pct=b[1],
        import_p75_pct=b[2],
        visits_lower_than_import_sites=int((values[:, 0] < values[:, 1]).sum()),
        visits_above_reference_sites=int((values[:, 0] > 100).sum()),
    )


def write(name, rows):
    data = pd.DataFrame(rows)
    data["attribution"] = ATTRIBUTION
    data.to_csv(HERE / f"{name}.csv", index=False, float_format="%.6f")
    print(name)
    print(data.drop(columns="attribution").round(2).to_string(index=False))


def main():
    days, holiday, change, paired, visits = paired_days()
    weekday = (days.weekday < 5) & ~holiday
    weekend = (days.weekday >= 5) & ~change
    wd = mean(paired[weekday])
    week = [
        summarise(paired, (days.weekday == i) & ~holiday, wd, name)
        for i, name in enumerate(("Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"))
    ]
    months = [
        summarise(paired, weekday & (days.month == i), wd, name)
        for i, name in enumerate(
            ("Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"), 1
        )
    ]
    assert sum(r["site_days"] for r in week) == 7691
    assert sum(r["site_days"] for r in months) == 5568
    write("visits_week_data", week)
    write("visits_month_data", months)
    # Sensitivities on all ordinary weekdays and on a fixed set present in every month.
    count = np.stack(
        [np.isfinite(paired[weekday & (days.month == i), :, 0]).sum(0) for i in range(1, 13)]
    )
    stable = count.min(0) >= 10
    assert stable.sum() == 21
    dec = weekday & (days.month == 12)
    baseline = mean(paired[weekday & (days.month <= 10)])
    checks = [
        summarise(paired, weekend, wd, "weekend"),
        summarise(paired, dec, baseline, "december_weekdays_vs_jan_oct"),
        summarise(paired[:, stable], weekend, wd[stable], "stable_weekend"),
        summarise(paired[:, stable], dec, wd[stable], "stable_december_weekdays"),
        summarise(paired[:, stable], dec, baseline[stable], "stable_december_weekdays_vs_jan_oct"),
    ]
    write("visits_checks", checks)
    no_meter_screen = 100 * visits[weekend].mean(0) / visits[weekday].mean(0)
    print(
        "Weekend visit median using every non-clock-change weekend date", np.median(no_meter_screen)
    )
    print(ATTRIBUTION)


if __name__ == "__main__":
    main()
