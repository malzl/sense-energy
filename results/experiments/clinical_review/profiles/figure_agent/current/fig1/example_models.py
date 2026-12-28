"""Extract the four forecasts of Fig. 1e: real readings, the paper's own seven-day models.

    .venv/bin/python results/experiments/clinical_review/profiles/figure_agent/current/fig1/example_models.py

Same anonymous site as c and d. Issue: 16:30 on Thursday 9 April 2026, the Thursday after Easter
(bank holidays on Friday 3 and Monday 6 April), so the last week is unusual and the next is not.
Chosen for explanation from the Thursday issues that follow a bank-holiday week.

Previous week, climatology and LightGBM: replayed from the saved fits of the seven-day benchmark
(``hospital_rolling/cpu_residuals.Replay``); medians checked against the archived errors.
Chronos-3 Large: the native forecast cache. All use meter history only.

Writes ``private/example_models.csv`` (this machine, mode 600), unsmoothed. Prints the week's
mean absolute errors beside the site's means over all 399 daily issues.
"""

import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[6]
sys.path.insert(0, str(ROOT / "code/scripts/hospital_rolling"))
sys.dont_write_bytecode = True

from cpu_residuals import DIRECTORY, Replay, inputs  # noqa: E402
from example_holiday_week import site_of  # noqa: E402
from grid import P, load  # noqa: E402
from stream import RAM  # noqa: E402

ISSUE = pd.Timestamp("2026-04-09 16:30")
ARMS = {"persistence": "lastweek", "climatology": "climatology", "fitted": "uni"}
LEVELS = {"q10": 0.1, "q50": 0.5, "q90": 0.9}


def main():
    a = load("main")
    times = pd.to_datetime(a["wall"])
    site = site_of(a, times)
    b = times.get_loc(ISSUE)
    i = int(np.flatnonzero(a["anchors"] == b)[0])
    y, scale = a["y"][:, site].astype(float), float(a["scale"][site])
    truth = y[b : b + 336]
    assert np.isfinite(y[b - 336 : b + 336]).all()
    ix = [int(np.flatnonzero(np.isclose(P, p))[0]) for p in LEVELS.values()]
    out = {}
    mean_mae = {}
    panel = inputs("uni")
    for name, arm in ARMS.items():
        q = Replay(arm, a=panel).forecast(b, [0])[0, site, :336].astype(float) * scale
        with np.load(DIRECTORY / arm / "daily.npz") as f:
            err = f["error"][:, 0, site].astype(float) * scale
        np.testing.assert_allclose(q[:, ix[1]] - truth, err[i], atol=1e-4)
        mean_mae[name] = np.nanmean(np.abs(err))
        out[name] = q[:, ix]
    with np.load(RAM / "native/large" / str(b) / "00.npz") as f:
        np.testing.assert_array_equal(f["p"], P)
        out["pretrained"] = f["q"][site, :336][:, ix].astype(float)

    frame = pd.DataFrame(
        {
            "start_local": times[b - 336 : b + 336].strftime("%Y-%m-%d %H:%M"),
            "day": np.arange(-336, 336) / 48,
            "holiday": a["holiday"][b - 336 : b + 336].astype(int),
            "observed_kwh": y[b - 336 : b + 336],
        }
    )
    for name, q in out.items():
        assert (np.diff(q, axis=1) >= 0).all()
        for k, col in enumerate(LEVELS):
            frame[f"{name}_{col}"] = np.r_[np.full(336, np.nan), q[:, k]]
    path = HERE / "private/example_models.csv"
    frame.to_csv(path, index=False)
    os.chmod(path, 0o600)
    print("bank holidays:", sorted(set(frame[frame.holiday > 0].start_local.str[:10])))
    for name, q in out.items():
        week = 100 * np.abs(q[:, 1] - truth).mean() / scale
        usual = f"{100 * mean_mae[name] / scale:.1f}" if name in mean_mae else "see below"
        inside = ((q[:, 0] <= truth) & (truth <= q[:, 2])).mean()
        print(f"{name:12s} MAE {week:5.1f} % (all issues {usual}), inside 80 %: {inside:.2f}")


if __name__ == "__main__":
    main()
