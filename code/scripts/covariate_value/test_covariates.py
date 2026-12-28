"""Numerical checks of masks, scores, case alignment and the one-fit prediction."""

import numpy as np
from analyse import gain
from data import OUT, dataset, synthetic
from direct import masks
from pilot import LEVELS, WEIGHTS
from shares import measures, projected


def test_scores():
    # Integration of the quantile score with constant end segments, checked on a point mass.
    assert len(LEVELS) == len(WEIGHTS) == 21
    np.testing.assert_allclose(WEIGHTS.sum(), 1)
    np.testing.assert_allclose(WEIGHTS, WEIGHTS[::-1])
    rng = np.random.default_rng(42)
    e = rng.normal(size=300)[:, None]
    score = 2 * np.maximum(e * LEVELS, e * (LEVELS - 1)) @ WEIGHTS
    np.testing.assert_allclose(score, np.abs(e[:, 0]))
    assert gain([100], [95]) > 0


def test_randomised_control():
    rng = np.random.default_rng(25)
    pool = rng.normal(size=(5, 80))
    ix = np.arange(5)
    x, y = synthetic(pool, ix, 123)
    z, _ = synthetic(pool, ix, 124)
    for result in (x, y, z):
        np.testing.assert_allclose(
            np.abs(np.fft.rfft(result)), np.abs(np.fft.rfft(pool)), atol=5.0e-6
        )
    assert np.abs(x - y).mean() > 0.2
    assert np.abs(x - z).mean() > 0.2
    a, b = synthetic(pool, ix, 123)
    np.testing.assert_array_equal(x, a)
    np.testing.assert_array_equal(y, b)


def test_mask():
    d = dict(seed=21, site=np.repeat(np.arange(4), 32), n=128)
    m = masks(d, 4, "mask")
    for s in range(4):
        # Each of the 16 subsets is represented twice per site.
        assert (np.bincount(m[d["site"] == s] @ (2 ** np.arange(4))) == 2).all()
    m1 = masks(d, 2, "r30")
    m2 = masks(d, 2, "r50")
    assert m1[:, 1].all() and m2[:, 1].all()
    assert np.all(m1 <= m2)
    assert abs(m1[:, 0].mean() - 0.30) < 0.03
    assert m2[:, 0].mean() == 0.5
    assert masks(d, 2, "z50")[:, 0].all()


def test_prediction():
    table = np.array([[11.0, 14.0], [16.0, 9.0]])
    assert projected(table, 0) < 0 and projected(table, 1) > 0
    np.testing.assert_allclose(projected(table, 0.5), 100 * (1 - 23 / 27))
    n = 64
    arm = np.repeat([0, 1], [32, 32])
    x = dict(
        mask=np.stack([arm.astype(bool), np.ones(n, bool)], 1),
        fold=np.repeat([0, 1, 2], n),
        c2=np.tile(table[arm, 0], 3),
        c12=np.tile(table[arm, 1], 3),
    )
    v, p, t = measures(x, "1")
    np.testing.assert_allclose(t, table)
    np.testing.assert_allclose(projected(t, p), v)


def test_dates():
    for source, count, sites, horizon, unit in [
        ("sparse", 2464, 77, 48, 48),
        ("epf", 840, 5, 24, 24),
        ("store", 2802, 934, 48, 1),
    ]:
        d = dataset(source, 21)
        train = d["fold"] == 0
        assert d["n"] == train.sum() == count
        assert len(np.unique(d["site"])) == sites
        assert d["X"].shape[2] == d["ctx"] + horizon
        assert d["X"].shape[1] == 8
        assert np.all(d["X"][:, 5] == 0)
        assert np.max(d["day"][train]) + horizon / unit <= np.min(d["day"][d["fold"] == 2])
        for site in np.unique(d["site"]):
            days = d["day"][(d["fold"] != 2) & (d["site"] == site)]
            assert np.diff(np.sort(days)).min() * unit >= d["ctx"] + horizon
        np.testing.assert_allclose(
            d["X"][:, 2].mean(1), d["X"][:, 3].mean(1), rtol=1.0e-5, atol=2.0e-5
        )
        assert np.any(d["X"][:, 2] != d["X"][:, 7])


def test_saved_scores():
    for f in OUT.glob("*.npz"):
        if "partial" in f.name or f.name.startswith("pipeline"):
            continue
        with np.load(f) as d:
            n = (d["fold"] == 0).sum()
            assert d["counts"].shape == (n,)
            for k in d.files:
                if k == "c" or k.startswith("c") and k[1:].isdigit():
                    assert np.isfinite(d[k]).all() and (d[k] >= 0).all()
                    assert d[k].shape == d["fold"].shape
            if "lora" in f.name or "full" in f.name:
                assert d["counts"].sum() == (1000 if "lora" in f.name else 2000) * (
                    11 if f.name.endswith("_12.npz") or "c2pair" in f.name else 16
                )


def test_pipeline_summary():
    from results import pipeline

    out = pipeline()
    if out is None or out.empty:
        return
    assert np.isfinite(out.gain).all()
    np.testing.assert_allclose(out.gain, 100 * (1 - out.alternative / out.base))


def test_conditional_swap():
    from diagnostics import randomisation_test

    for sign, expected in ((0, 1.0), (-1, 1.0), (1, 0.001)):
        assert randomisation_test(np.full(128, sign), 999) == expected


def test_identical_exposures():
    from analyse import get, paired

    for path in OUT.glob("*_c2pair_full_12_11_steps_default_*.npz"):
        if "partial" in path.name:
            continue
        d = get(path)
        assert d["mask"].all()
        for variant in ("10", "01", "mask"):
            ref = path.with_name(path.name.replace("_11_", "_" + variant + "_"))
            if not ref.exists():
                continue
            v = get(ref)
            paired(d, v)
            np.testing.assert_array_equal(v["counts"], d["counts"])
            if variant != "mask":
                assert (v["mask"] == np.array([int(a) for a in variant])).all()


def test_all_days():
    from analyse import get

    path = OUT / "dose_daily.npz"
    if not path.exists():
        return
    v = get(path)
    assert v["all_counts"].sum() == 48736
    assert v["all_counts"] @ np.arange(len(v["all_counts"])) == 22000
    for i, cap in enumerate((96, 16, 32)):
        assert np.bincount(v["site"][v["fold"] == i]).max() <= cap


def test_schedules_do_not_mix():
    import pandas as pd
    from analyse import rankings

    if not (OUT / "estimates.csv").exists():
        return
    schema = {"epoch": str, "lr": str, "channels": str, "budget": str, "channel": str}
    scores = pd.read_csv(OUT / "estimates.csv", dtype=schema)
    m = pd.read_csv(OUT / "mask_means.csv", dtype=schema)
    r = rankings(scores, m)
    assert not r.duplicated(
        ["dataset", "family", "schedule", "seed", "channels", "epoch", "method"]
    ).any()
    assert set(r.loc[r.family == "c2pair", "schedule"]) <= {"full"}
    assert (r.loc[r.method != "no value", "rho"].abs() <= 1.00001).all()
