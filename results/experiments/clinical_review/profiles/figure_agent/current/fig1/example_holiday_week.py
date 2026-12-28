"""Find and extract a Fig. 1c week with a weekend and a bank holiday Monday (request of 22 December 2026).

    .venv/bin/python results/experiments/clinical_review/profiles/figure_agent/current/fig1/example_holiday_week.py [--issue "YYYY-MM-DD 16:30"]

Same anonymous inpatient site and model as the brief's example (Chronos-3 Large, meter history
alone, daily issue at 16:30, 103 native levels), located as ``hospital_rolling/brief_framework.py``
does (match of the earlier example readings; the site index stays in memory). Reads the native
forecast cache read-only and imports the rolling code read-only.

Without ``--issue`` it lists the candidate issues: the Thursday before each test-period bank
holiday Monday, and the Wednesday before each Good Friday (Easter weeks), with completeness,
week CRPS and 80 % coverage, and the bank-holiday Monday's daytime observed and median forecast.
With ``--issue`` it writes ``private/example_week.csv``, ``private/quantiles.csv`` and
``private/verification_halfhour.csv`` (anonymous, this machine only, mode 600): the 129
half-hours before the issue and the 336 after it, and two verification half-hours chosen by rule
(10:30 on the first ordinary weekday target, and the bank-holiday Monday half-hour with the
largest CRPS between 08:00 and 18:00).
"""

import argparse
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[6]
sys.path.insert(0, str(ROOT / "code/scripts/hospital_rolling"))

from cadence_scores import schema  # noqa: E402
from grid import load  # noqa: E402
from stream import RAM  # noqa: E402
from verify import exact  # noqa: E402

OLD_WEEK = HERE.parents[1] / "framework/figure1_v2/data/example_week.csv"
PRIVATE = HERE / "private"
TIME = "%Y-%m-%d %H:%M"
HISTORY = 129
I10, I90 = 11, 91  # level indices of 0.1 and 0.9


def site_of(a, times):
    old = pd.read_csv(OLD_WEEK)
    slots = times.get_indexer(pd.to_datetime(old.start_local))
    same = np.isclose(a["y"][slots], old.observed_kwh.to_numpy()[:, None], rtol=0, atol=1e-5).all(0)
    (site,) = np.flatnonzero(same)
    assert a["service"][site] == 1
    return site


def forecast(b, site, p):
    with np.load(RAM / "native/large" / str(b) / "00.npz") as f:
        assert f["origin"].item() == b
        np.testing.assert_array_equal(f["p"], p)
        q = f["q"][site, :336].astype(float)
    assert np.isfinite(q).all() and (np.diff(q, axis=1) >= 0).all()
    return q


def week(a, times, site, b, p):
    idx = np.arange(b - HISTORY, b + 336)
    y = a["y"][idx, site].astype(float)
    q = forecast(b, site, p)
    truth = y[-336:]
    score = np.array([exact(x, p, obs, obs)[0] for x, obs in zip(q, truth, strict=True)])
    lo, hi = q[:, I10], q[:, I90]
    return idx, y, q, score, (lo <= truth) & (truth <= hi)


def candidates(times, hol):
    test = hol[(hol >= "2025-04-01") & (hol <= "2026-05-08")]
    out = []
    for d in test:
        if d.dayofweek == 0:  # bank holiday Monday: issue on the Thursday before
            out.append((d, d - pd.Timedelta(4, unit="D")))
        if d.dayofweek == 4:  # Good Friday: issue on the Wednesday before
            out.append((d, d - pd.Timedelta(2, unit="D")))
    return [(d, (i + pd.Timedelta(16.5, unit="h"))) for d, i in out]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--issue")
    args = ap.parse_args()
    a = load("main")
    times = pd.to_datetime(a["wall"])
    site = site_of(a, times)
    revision, p = schema("large")
    assert len(p) == 103 and p[51] == 0.5
    assert np.flatnonzero(p == 0.1).tolist() == [I10] and np.flatnonzero(p == 0.9).tolist() == [I90]
    days = pd.to_datetime(a["wall"][::48])
    hol = days[(a["holiday"][::48] > 0) & (days.dayofweek < 5)]
    anchors = set(a["anchors"].astype(int).tolist())

    if not args.issue:
        for day, issue in candidates(times, hol):
            b = times.get_loc(issue)
            if b not in anchors:
                print(day.date(), "no issue at", issue)
                continue
            idx, y, q, score, inside = week(a, times, site, b, p)
            t = times[idx[-336:]]
            mon = (t.normalize() == day) & (t.hour >= 8) & (t.hour < 18)
            print(f"{day:%a %d %b %Y}  issue {issue:%a %d %b %H:%M}  complete {np.isfinite(y).all()}  "
                  f"CRPS {np.nanmean(score):.3f} kWh  inside80 {int(inside.sum())}/336  "
                  f"holiday 08-18 observed {np.nanmean(y[-336:][mon]):.2f} median {q[mon, 51].mean():.2f}")  # fmt: skip
        return

    issue = pd.Timestamp(args.issue)
    b = times.get_loc(issue)
    assert b in anchors and a["ok"][b, site]
    idx, y, q, score, inside = week(a, times, site, b, p)
    assert np.isfinite(y).all() and np.all(np.diff(a["utc"][idx]) == 1800000000000)
    frame = pd.DataFrame(
        dict(
            start_local=times[idx].strftime(TIME),
            end_local=times[idx + 1].strftime(TIME),
            role=np.where(idx < b, "history", "target"),
            lead_end_h=np.where(idx < b, np.nan, (idx + 1 - b) / 2),
            observed_kwh=y,
        )
    )
    target = frame.role.eq("target")
    for prob in [10, 25, 50, 75, 90]:
        (col,) = np.flatnonzero(p == prob / 100)
        frame.loc[target, f"q{prob}_kwh"] = q[:, col]
    frame.loc[target, "crps103_kwh"] = score
    frame.loc[target, "inside_80"] = inside.astype(int)
    t = times[idx[-336:]]
    hol_days = [d for d in hol if t[0].normalize() <= d <= t[-1].normalize()]
    ordinary = [
        d
        for d in t.normalize().unique()
        if d.dayofweek < 5 and d not in hol_days and d + pd.Timedelta(10.5, unit="h") >= issue
    ]
    first = times.get_loc(ordinary[0] + pd.Timedelta(10.5, unit="h")) - b
    monday = next(d for d in hol_days if d.dayofweek == 0)
    window = np.flatnonzero((t.normalize() == monday) & (t.hour >= 8) & (t.hour < 18))
    worst = window[np.argmax(score[window])]
    picks = [first, worst]
    assert 0 <= first < 336 and 0 <= worst < 336
    quantiles = pd.DataFrame(
        dict(
            start_local=np.repeat(t.strftime(TIME), len(p)),
            level=np.tile(p, 336),
            quantile_kwh=q.ravel(),
        )
    )
    glyph = quantiles[quantiles.start_local.isin(t[picks].strftime(TIME))].merge(
        frame[["start_local", "observed_kwh", "inside_80", "crps103_kwh", "lead_end_h"]],
        on="start_local",
    )
    os.umask(0o077)
    PRIVATE.mkdir(mode=0o700, exist_ok=True)
    for name, f in (
        ("example_week", frame),
        ("quantiles", quantiles),
        ("verification_halfhour", glyph),
    ):
        f.to_csv(PRIVATE / f"{name}.csv", index=False)
        (PRIVATE / f"{name}.csv").chmod(0o600)
    print(f"issue {issue}  holidays {[str(d.date()) for d in hol_days]}  CRPS {score.mean():.4f} kWh  "
          f"inside80 {int(inside.sum())}/336")  # fmt: skip
    for k in picks:
        print(f"  verification {t[k]:%a %d %b %H:%M}  observed {y[HISTORY + k]:.2f}  q10 {q[k, I10]:.2f}  "
              f"median {q[k, 51]:.2f}  q90 {q[k, I90]:.2f}  inside {bool(inside[k])}  CRPS {score[k]:.3f}")  # fmt: skip


if __name__ == "__main__":
    main()
