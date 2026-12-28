"""IFS only. Four fixed perturbed members, matched to the original six-hour knots."""

import os
import numpy as np
from ensemble_source import WX, DAYS, save
from ensemble_weather import FIELDS, calibrate
from grid import load, PRIV

WHERE = WX / "ifs4"
MEMBERS = np.arange(1, 5)


def prepare():
    WHERE.mkdir(exist_ok=True, mode=0o700)
    src = WX / "ifs"
    with np.load(src / "info.npz") as f:
        info = dict(f)
    h = info["hours"]
    keep = np.where(h % 6 == 0)[0]
    np.testing.assert_array_equal(h[keep], np.arange(6, 229, 6))
    np.testing.assert_array_equal(info["days"], np.arange(len(DAYS)))
    obs = {}
    for k in FIELDS:
        x = np.load(src / (k + "_raw.npy"), mmap_mode="r")
        y = np.load(src / "obs.npz")[k]
        assert x.shape == (len(DAYS), 40, len(h), 51)
        if k == "temp":
            # Verify site mapping and the exact six-hour temperature control of the paper.
            for panel, idx in [("main", info["map"][:77]), ("visit", info["map"][77:])]:
                with np.load(PRIV / (panel + "_weather.npz")) as w:
                    np.testing.assert_allclose(
                        x[:, :, :, 0][:, :, keep][:, idx], w["temp"][:, :, 1:], rtol=0, atol=1e-5
                    )
        z = x[:, :, :, 1:5][:, :, keep, :].copy()
        target = y[:, :, keep].copy()
        if k in ["rain_mean", "sun_mean"]:
            idx = keep[:24]
            assert ((h[idx] - h[idx - 1]) == 3).all()
            z[:, :, :24] = (z[:, :, :24] + x[:, :, :, 1:5][:, :, idx - 1, :]) / 2
            target[:, :, :24] = (target[:, :, :24] + y[:, :, idx - 1]) / 2
        assert np.isfinite(z).all() and np.isfinite(target).all()
        np.save(WHERE / (k + "_raw.npy"), np.ascontiguousarray(z))
        obs[k] = target
    save(WHERE / "obs.npz", **obs)
    save(
        WHERE / "info.npz",
        hours=h[keep],
        members=4,
        map=info["map"],
        days=info["days"],
        ids=MEMBERS,
    )
    print("verified IFS mapping and control, full period, four perturbations", flush=True)


def pack(k):
    info = np.load(WHERE / "info.npz")
    warm = int(np.load(WHERE / (k + "_fit.npz"))["warm"])
    values = np.load(WHERE / (k + "_ecc.npy"), mmap_mode="r")
    raw = np.load(WHERE / (k + "_raw.npy"), mmap_mode="r")
    assert values.shape[-1] == 4 and np.isfinite(values).all()
    # If two raw members differ in rank, ECC cannot reverse their ordering.
    for j in range(4):
        for l in range(j):
            assert not (((values[..., j] - values[..., l]) * (raw[..., j] - raw[..., l])) < 0).any()
    for panel, idx in [("main", info["map"][:77]), ("visit", info["map"][77:])]:
        a = load(panel)
        assert a["split"][0] // 48 > warm
        # The first available future weather lead is at least 8 h after the model run.
        # The extra element is a placeholder for 0 h, never accessed by the forecast design.
        stats = {}
        for attr, fn in [("mean", np.mean), ("sd", np.std)]:
            v = fn(values, axis=-1)[:, idx]
            stats[attr] = np.pad(v, [(0, 0), (0, 0), (1, 0)], constant_values=np.nan)
        save(WHERE / (panel + "_" + k + ".npz"), **stats, warm=warm, members=MEMBERS)


if __name__ == "__main__":
    os.umask(0o077)
    if not (WHERE / "info.npz").exists():
        prepare()
    for k in FIELDS:
        calibrate("ifs4", k, 16)
        pack(k)
        print(k, "available", flush=True)
