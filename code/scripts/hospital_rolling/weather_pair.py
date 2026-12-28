"""Align the issued 00 UTC IFS ensemble and station blend for the next local day."""

import os

import numpy as np
import pandas as pd
from grid import DATA, HALF, PANEL, PRIV, load, save
from stream import DAYS, PREFIX, RAM, STEP, grid

BASE = PRIV / "recalibration"
INPUT = BASE / "weather_inputs.npz"


def prepare():
    a = load("main")
    tr, te, va, ve, ts, stop = a["split"]
    site = pd.read_csv(PANEL / "roster.csv").sort_values("j").site.tolist()
    obs = pd.concat(
        [
            pd.read_parquet(f, columns=site)
            for f in sorted((DATA / "interim/thermal").glob("observed_temp_20*.parquet"))
        ]
    )
    obs = obs[~obs.index.duplicated()].reindex(pd.to_datetime(a["utc"], unit="ns", utc=True))
    t = np.arange(tr + 29 * 48, stop - 47, 48)
    subset = np.select(
        [t < te, (va <= t) & (t < ve), (ts <= t) & np.isin(t - 15, a["anchors"])], [0, 1, 2], -1
    )
    valid = (subset >= 0) & (a["clock"][t + 47] == a["clock"][t - 16])
    t, subset = t[valid], subset[valid]
    b = t - 15
    assert (b % 48 == 33).all()
    np.testing.assert_array_equal(b[subset == 2], a["anchors"])
    targets = t[:, None] + np.arange(0, 48, 2)
    np.testing.assert_array_equal(
        a["utc"][targets] - a["utc"][b, None],
        np.broadcast_to((targets - b[:, None]) * HALF, targets.shape),
    )
    truth = obs.to_numpy("f")[targets].transpose(0, 2, 1)
    _, inv = grid()
    out = np.empty((len(t), len(site), 24, 51), "f")
    with np.load(PRIV / "main_weather.npz") as f:
        control = f["temp"]
    for i, k in enumerate(b // 48):
        path = PREFIX / f"{k:04d}.npz"
        orig = RAM / "source" / path.name
        with np.load(orig if orig.exists() else path) as f:
            init = int(f["init"])
            assert init == DAYS[k].value and init + 8 * 2 * HALF <= a["utc"][b[i]]
            x = f["values"][0]
        delta = a["utc"][targets[i]] - init
        assert (delta % (2 * HALF) == 0).all()
        hours = delta // (2 * HALF)
        assert hours[0] in [23, 24] and hours[-1] in [46, 47]
        left = np.searchsorted(STEP, hours, side="right") - 1
        w = ((hours - STEP[left]) / 3.0)[:, None, None]
        interp = np.where(w == 0, x[left], x[left] * (1 - w) + x[left + 1] * w)
        out[i] = interp.transpose(2, 0, 1)[inv[: len(site)]]
        knots = hours % 6 == 0
        np.testing.assert_allclose(
            out[i, :, :, 0][:, knots], control[k][:, hours[knots] // 6], equal_nan=True, atol=1e-5
        )
    print("Subsets", np.bincount(subset), "temperature range", np.nanmin(out), np.nanmax(out))
    for k in range(3):
        days = subset == k
        m = np.isfinite(a["y"][t[:, None] + np.arange(48)]).all(1) & a["ok"][b]
        q = np.isfinite(out).all((2, 3))
        v = np.isfinite(truth).all(2)
        print(
            k,
            "total, forecasts, observed, meter, jointly complete",
            [int(f[days].sum()) for f in (np.ones_like(v), q, v, m, m & q & v)],
            "joint per site",
            np.percentile((m & q & v)[days].sum(0), [0, 50, 100]),
        )
    save(INPUT, t=t, b=b, subset=subset, forecast=out, observed=truth, split=a["split"])


if __name__ == "__main__":
    os.umask(0o077)
    prepare()
