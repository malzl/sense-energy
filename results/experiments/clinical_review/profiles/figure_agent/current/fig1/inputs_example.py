"""Extract the model inputs of the Fig. 1c issue for panel d (request of 22 December 2026).

    .venv/bin/python results/experiments/clinical_review/profiles/figure_agent/current/fig1/inputs_example.py

Same anonymous site and issue as c (16:30 on Thursday 30 April 2026). One row per half-hour from
14 days before the issue to 7 days after it (1,008 rows), written only to
``private/inputs_example.csv`` (this machine, mode 600):

- ``history_kwh``: meter readings before the issue (the series the models condition on); empty
  after it.
- ``holiday``, ``weekday``: the calendar input (bank-holiday flag as the models receive it).
- ``temp_c``: the temperature input exactly as ``hospital_rolling/frozen.values`` builds it: the
  control member of the 00 UTC ECMWF ensemble run of the slot's own day for past slots and of the
  issue day for every future slot, linearly interpolated between six-hourly steps. Checked against
  ``frozen.values`` on the model's own arrays.
- ``temp_q10`` ... ``temp_q90``: the same interpolation applied to each of the 51 members of the
  same run at the site's grid point (raw runs in the rolling RAM cache, read-only); quantiles across
  members. Member 0 is checked against the control used by the models.
- ``typical_c``: the typical-temperature input (``frozen.setup``, field ``normal``): for each lead
  step, the mean of the control forecasts of the 31 runs centred one year (365 runs) earlier.
  Checked against ``frozen.values``. ``typical_q10``/``typical_q90``: the 10th and 90th percentiles
  of the same 31 values (the spread being averaged), interpolated the same way.
"""

import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[6]
sys.path.insert(0, str(ROOT / "code/scripts/hospital_rolling"))
sys.path.insert(1, str(ROOT / "code/scripts/hospital_forecast_v2"))
sys.dont_write_bytecode = True

from example_holiday_week import site_of  # noqa: E402
from frozen import values  # noqa: E402
from grid import HALF, load  # noqa: E402
from stream import DAYS, RAM, STEP, grid  # noqa: E402

ISSUE = "2026-04-30 16:30"
BEFORE, AFTER = 14 * 48, 7 * 48
LEVELS = (0.1, 0.25, 0.5, 0.75, 0.9)
STEPS = np.arange(0, 229, 6)


def rolling_year_before(v, how):
    """31-run centred window one year earlier, along the run axis (as ``frozen.setup``)."""
    frame = pd.DataFrame(v.reshape(len(v), -1)).rolling(31, center=True, min_periods=1)
    out = frame.mean() if how == "mean" else frame.quantile(how)
    return out.shift(365).to_numpy("f").reshape(v.shape)


def interpolate(z, slotutc, ids, runs):
    """``frozen.values`` for one site: z has shape (runs, steps); temperature is interpolated."""
    step = slotutc[ids] - 48 * runs
    left, right = step // 12, (step + 11) // 12
    lo, hi = z[runs, left], z[runs, right]
    return lo + (hi - lo) * (step % 12) / 12


def main():
    a = load("main")
    times = pd.to_datetime(a["wall"])
    site = site_of(a, times)
    b = times.get_loc(pd.Timestamp(ISSUE))
    assert b in set(a["anchors"].astype(int).tolist())
    ids = np.arange(b - BEFORE, b + AFTER)
    slotutc = (a["utc"] - a["wall"][0]) // HALF
    runs_all = (slotutc - 16) // 48
    runs = np.where(ids < b, runs_all[ids], runs_all[b])
    assert DAYS[runs_all[b]] == pd.Timestamp("2026-04-30")

    with np.load(RAM / "main_weather.npz") as w:
        temp = w["temp"]
    assert temp.shape[0] == len(DAYS) == 1249
    model = dict(wall=a["wall"], slotutc=slotutc, cov={"temp": temp})
    model["normal"] = rolling_year_before(temp, "mean")
    want_t = np.concatenate(
        [
            values(model, "temp", ids[ids < b], runs_all[ids[ids < b]])[:, site],
            values(model, "temp", ids[ids >= b], np.full((ids >= b).sum(), runs_all[b]))[:, site],
        ]
    )
    want_n = np.concatenate(
        [
            values(model, "normal", ids[ids < b], runs_all[ids[ids < b]])[:, site],
            values(model, "normal", ids[ids >= b], np.full((ids >= b).sum(), runs_all[b]))[:, site],
        ]
    )

    z = temp[:, site].astype(float)
    t = interpolate(z, slotutc, ids, runs)
    np.testing.assert_allclose(t, want_t, rtol=0, atol=1e-4)
    typical = {"typical_c": rolling_year_before(temp[:, site], "mean")}
    for q in (0.1, 0.9):
        typical[f"typical_q{round(q * 100)}"] = rolling_year_before(temp[:, site], q)
    typ = {k: interpolate(v.astype(float), slotutc, ids, runs) for k, v in typical.items()}
    np.testing.assert_allclose(typ["typical_c"], want_n, rtol=0, atol=1e-4)

    # Members of each run used, at the site's grid point (six-hourly steps as in week.reduce_run).
    _, inv = grid()
    g = inv[site]
    take = np.searchsorted(STEP, STEPS)
    assert np.all(STEP[take] == STEPS)
    members = {}
    for r in np.unique(runs):
        with np.load(RAM / "ecmwf" / f"{r:04d}.npz") as f:
            assert f["init"] == DAYS[r].value
            m = f["values"][0][take][:, :, g].astype(float)  # (steps, members)
        assert m.shape == (39, 51) and np.isfinite(m).all()
        np.testing.assert_allclose(m[:, 0], z[r], rtol=0, atol=1e-4)
        members[r] = m
    traj = np.empty((len(ids), 51))
    step = slotutc[ids] - 48 * runs
    left, right = step // 12, (step + 11) // 12
    for k, r in enumerate(runs):
        lo, hi = members[r][left[k]], members[r][right[k]]
        traj[k] = lo + (hi - lo) * (step[k] % 12) / 12
    np.testing.assert_allclose(traj[:, 0], t, rtol=0, atol=1e-4)

    hist = a["y"][ids, site].astype(float)
    assert np.isfinite(hist[ids < b]).all()
    out = pd.DataFrame(
        {
            "start_local": times[ids].strftime("%Y-%m-%d %H:%M"),
            "after_issue": ids >= b,
            "history_kwh": np.where(ids < b, hist, np.nan),
            "holiday": a["holiday"][ids].astype(int),
            "weekday": times[ids].dayofweek,
            "run_utc": DAYS[runs].strftime("%Y-%m-%dT00:00Z"),
            "lead_h": step / 2,
            "temp_c": t,
            **{f"temp_q{round(q * 100)}": np.quantile(traj, q, axis=1) for q in LEVELS},
            **typ,
        }
    )
    assert out.loc[out.holiday.eq(1), "start_local"].str[:10].unique().tolist() == ["2026-05-04"]
    PRIVATE = HERE / "private"
    path = PRIVATE / "inputs_example.csv"
    out.to_csv(path, index=False)
    os.chmod(path, 0o600)
    after = out[out.after_issue]
    print(
        "rows",
        len(out),
        "| temp", round(out.temp_c.min(), 1), "to", round(out.temp_c.max(), 1),
        "| member 10-90 width day 1 / day 7:",
        round((after.temp_q90 - after.temp_q10).iloc[:48].mean(), 2),
        round((after.temp_q90 - after.temp_q10).iloc[-48:].mean(), 2),
        "| typical 10-90 width:", round((out.typical_q90 - out.typical_q10).mean(), 2),
    )  # fmt: skip


if __name__ == "__main__":
    main()
