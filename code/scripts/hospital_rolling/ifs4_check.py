"""Input audit for both panels plus an issue-matched weather verification table."""

import os
import numpy as np
import pandas as pd
from scipy.optimize import check_grad
from ensemble_source import ROLL
from ensemble_weather import objective, design, FIELDS
from ifs4_native import WX4, KEYS, OFFSET, make, prepare
from frozen import setup, inputs
from grid import HALF


def check_model(key):
    a = make(key, "mean")
    baseline = setup(key)
    assert a["fields"] == baseline["fields"]
    anchors = a["anchors"]
    transitions = np.where(np.diff(anchors) > 48)[0]
    selected = np.unique(np.r_[0, transitions, transitions + 1, len(anchors) - 1])
    for off in OFFSET:
        for b in anchors[selected]:
            u = int(b + off)
            x, z = prepare(a, key, u)
            x0, z0, _, _ = inputs(baseline, key, u)
            assert x.shape == x0.shape and z.shape == z0.shape
            for j, k in enumerate(["meter"] + a["fields"]):
                if k not in FIELDS:
                    np.testing.assert_array_equal(x[:, j], x0[:, j])
                    np.testing.assert_array_equal(z[:, j], z0[:, j])
                else:
                    idx = np.load(WX4 / "info.npz")["map"]
                    idx = idx[77:] if len(x) == 31 else idx[:77]
                    v = np.load(WX4 / (k + "_ecc.npy"), mmap_mode="r")
                    r = int(a["runs"][u])
                    y = v[r, idx].mean(axis=-1)
                    dt = (a["utc"][u] - a["wall"][0]) // HALF - r * 48
                    # Use the UTC timestamp of each local slot as in the original benchmark.
                    # Across a clock change, scores stop before the UTC offset changes.
                    targets = u + np.arange(384)
                    ii = targets.clip(max=len(a["utc"]) - 1)
                    step = (a["utc"][ii] - a["wall"][0]) // HALF + targets - ii - r * 48
                    scored = (targets < a["split"][-1]) & (a["clock"][ii] == a["clock"][u - 1])
                    assert (step[scored] == (dt + np.arange(384))[scored]).all()
                    left = step // 12 - 1
                    right = (step + 11) // 12 - 1
                    assert dt >= 16 and right.max() < 38
                    pred = y[:, right]
                    if k not in ("sun_mean", "rain_mean"):
                        pred = y[:, left] + (pred - y[:, left]) * (step % 12) / 12
                    np.testing.assert_allclose(z[:, j], pred, rtol=1e-5, atol=2e-5)
                    assert not np.array_equal(z[:, j], z0[:, j])
    print(key, len(selected) * 4, "input checks passed", flush=True)


def weather():
    a = make("temperature", "mean")
    info = np.load(WX4 / "info.npz")
    days = a["runs"][a["anchors"]]
    ix = info["map"][:77]
    h = info["hours"]
    # Select six-hour valid times falling within the same 168 h rolling window.
    u = a["anchors"]
    t = days[:, None] * 48 + 2 * h - a["slotutc"][u, None]
    valid = (t >= 0) & (t < 336)
    v = u[:, None] + t
    end = a["split"][-1]
    valid &= (v >= a["split"][-2]) & (v < end)
    valid &= a["clock"][v.clip(0, end - 1)] == a["clock"][u - 1, None]
    rows = []
    for k in FIELDS:
        with np.load(WX4 / (k + "_fit.npz")) as f:
            crps = f["crps"][:, days][:, :, ix]
            assert (days >= int(f["warm"])).all()
        for d in range(8):
            use = valid if d == 0 else valid & (t // 48 == d - 1)
            raw, ecc = crps.transpose(0, 1, 3, 2)[:, use].mean(axis=(1, 2), dtype="d")
            rows.append(
                dict(
                    variable=k.replace("_mean", ""),
                    lead="week" if not d else "day_" + str(d),
                    cases=int(use.sum()) * len(ix),
                    raw_crps=raw,
                    calibrated_crps=ecc,
                )
            )
    pd.DataFrame(rows).to_csv(
        ROLL / "ensemble" / "ifs4" / "weather.csv", index=False, float_format="%.8g"
    )


def gradient():
    rng = np.random.default_rng(42)
    X, V = design(rng.normal(size=(10, 3, 7)), np.arange(3), 1)
    for lower, upper in [(-np.inf, np.inf), (0, np.inf), (0, 1)]:
        args = (
            X.reshape(-1, 4),
            V.reshape(-1, 2),
            np.clip(rng.normal(size=30), lower, upper),
            lower,
            upper,
        )
        err = check_grad(
            lambda p: objective(p, *args)[0],
            lambda p: objective(p, *args)[1],
            [0.5, 1, 0.1, 0.1, 0.1, 1],
        )
        assert err < 1e-6


if __name__ == "__main__":
    os.umask(0o077)
    gradient()
    weather()
    for key in KEYS:
        check_model(key)
