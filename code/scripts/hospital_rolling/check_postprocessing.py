"""Integrity checks for the second-stage calibrators and the weather experiment."""

import numpy as np
from conditional_calibration import learned_maps
from grid import load
from recalibrate import PUBLIC, ROOT, SITE
from weather_coupling import ARCHIVE, PROBS, leaf_quantiles, quantities, ranks, scores


def test_future():
    with np.load(SITE / "c2_1440.npz") as f:
        p = f["p"]
    r = np.random.default_rng(312)
    h = r.multinomial(12, np.diff(np.r_[0, p, 1]), size=(60, 4, 7, 4)).astype("u1")
    b = load("main")["anchors"][: len(h)]
    labels, curves, n = learned_maps(h, b, p)
    assert np.array_equal(n, [0, 1, 3])
    # At origin 28 the lead-seven block of origin 22 has yet to end.
    changed = h.copy()
    changed[22:, :, 6] = 0
    changed[28:] = 0
    _, alternative, _ = learned_maps(changed, b, p)
    np.testing.assert_array_equal(curves[:2], alternative[:2])
    np.testing.assert_array_equal(
        curves[labels[0]], np.broadcast_to(np.arange(len(p)), curves[0].shape)
    )
    assert np.all(np.diff(curves, axis=-1) >= 0)
    print("Verified identity, ordered levels and invariance to later observations.")


def test_weather():
    rng = np.random.default_rng(324)
    x = rng.normal(size=(5, 24, 51))
    y = rng.normal(size=(5, 24))
    ref = np.abs(x - y[..., None]).mean(-1) - 0.5 * np.abs(x[..., None, :] - x[..., :, None]).mean(
        (-1, -2)
    )
    np.testing.assert_allclose(scores(x, y)[..., 0], ref, rtol=1e-12)
    z = np.rint(x)
    restored = np.take_along_axis(np.sort(z, axis=-1), ranks(z, 600), axis=-1)
    np.testing.assert_array_equal(z, restored)
    # First leaf has two observations, second has four. An arithmetic average
    # of tree predictions would lose the upper tail and fail this check.
    q = leaf_quantiles(
        np.arange(4.0),
        np.array([[0, 1, 2, 3], [0, 1, 2, 3]]),
        np.array([[0, 2, 4], [0, 4, 4]]),
        np.array([[0, 0]]),
        PROBS,
    )
    np.testing.assert_array_equal(q[0], np.searchsorted([0.375, 0.75, 0.875, 1.0], PROBS))
    pred = rng.normal(size=(3, 48, 5))
    err = rng.normal(size=(7, 48))
    ref = np.maximum(0, pred[:, :, :, None] + err.T[None, :, None, :])
    a, b = quantities(pred, err)
    np.testing.assert_allclose(a, ref.max(1).reshape(3, -1))
    np.testing.assert_allclose(b, ref[:, 24:36].sum(1).reshape(3, -1))
    with np.load(ARCHIVE) as f, np.load(ROOT / "weather_inputs.npz") as w:
        ix = f["analogue_rows"]
        assert (w["subset"][ix[ix >= 0]] == 0).all()
        assert np.isfinite(f["weather"][:, 0, :, :, 0]).sum() == 24 * 26236
        assert np.isfinite(f["scores"][:, 0, :, 0, 0]).sum() == 26236
        np.testing.assert_array_equal(f["anchors"], w["b"][w["subset"] == 2])
    for name in ["main", "visit"]:
        a = load(name)
        with np.load(ROOT / (name + "_emos.npz")) as f:
            np.testing.assert_array_equal(f["split"], a["split"])
            audit = f["audit"]
            day0 = a["wall"][0] // 86400000000000
            assert np.all(audit[:, 5] < day0 + audit[:, 0] - 30)
            assert np.all(audit[:, 0] <= a["split"][1] // 48)
            assert np.all(f["temp_sd"] > 0)
    print(
        "Verified QRF weights, CRPS, rank ties, peak, energy, training analogues and EMOS cutoffs."
    )


def test_tables():
    import pandas as pd

    x = pd.read_csv(PUBLIC / "demand.csv")
    assert not x.duplicated(["key", "refresh_h", "group", "period", "method"]).any()
    assert x.groupby(["key", "refresh_h", "group", "period"]).forecasts.nunique().max() == 1
    assert (x.coverage50 <= x.coverage80).all() and (x.coverage80 <= x.coverage90).all()
    assert x.query("method=='original'").delta_crps.eq(0).all()
    z = x.query("group=='all' and period=='week' and refresh_h==24")
    assert set(z.query("key=='large'").method) == {
        "original",
        "pooled",
        "site",
        "clock",
        "affine",
        "qrf_pit",
        "drn_pit",
        "bqn_pit",
    }
    print("Paired score records verified for", len(z), "daily rows.")


if __name__ == "__main__":
    test_weather()
    test_future()
    test_tables()
