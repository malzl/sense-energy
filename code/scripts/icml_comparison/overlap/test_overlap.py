"""Small independent checks for timing, CRPS, matching and inference."""

import numpy as np
from compare import compare, matched
from experiments import member_crps
from exposures import coverage
from sampling import DOSES, SOURCES, H, blocks, empirical, read


def test_discrete_crps():
    gen = np.random.default_rng(99)
    q = gen.normal(size=(8, 9, 48))
    y = gen.normal(size=(8, 48))
    scale = gen.uniform(0.1, 10, 8)
    draws = np.repeat(np.sort(q, axis=1), [3, 2, 2, 2, 2, 2, 2, 2, 3], axis=1)
    expected = 100 * member_crps(draws, y).mean(1) / scale
    np.testing.assert_allclose(empirical(q, y, scale), expected, rtol=1e-14)


def test_counts_with_replacement():
    w = 7
    origins = np.array([0, 5, 5, 19, 57])
    x = np.bincount(origins, minlength=64)[None]
    naive = np.array([((i >= origins) & (i < origins + w)).sum() for i in range(64)])
    np.testing.assert_array_equal(coverage(x, w)[0], naive)


def test_schedules():
    for src in SOURCES:
        d = read(src)
        n = d["day"].shape[0]
        np.testing.assert_array_equal(d["day"] * 48 - d["origin"], np.full(n, 15))
        assert np.isfinite(d["x"][d["j"][:, None], d["day"][:, None] * 48 + np.arange(48)]).all()
        lengths = []
        for f in [0, 1]:
            old = blocks(d, f, 0, 103)
            current = blocks(d, f, 1, 103)
            for (s, at), (s2, at2) in zip(old, current, strict=True):
                np.testing.assert_array_equal(s, s2)
                assert np.all(d["fold"][s] == f)
                assert np.max(at + H) <= d["origin"].min() and np.max(at2 + H) <= d["x"].shape[1]
                for a in (at, at2):
                    assert np.isfinite(d["x"][s[:, None], a[:, None] + np.arange(H)]).all()
                lengths.extend((len(at), len(at2)))
        assert len(set(lengths)) == 1


def test_fold_selection(monkeypatch):
    def fake(name):
        if name == "sense_refs":
            return {"lear": np.zeros(4), "lightgbm": np.zeros(4)}
        if name.endswith("_frozen"):
            return {"score": np.zeros(4)}
        f, p = map(int, name.split("_")[-2:])
        return {"score": np.full((len(DOSES), 4), f + 2 * p)}

    monkeypatch.setattr("compare.read", fake)
    d = dict(j=np.arange(4), fold=np.array([0, 1, 1, 0]))
    res = matched("sense", d, [103, 239, 379])
    for arm, values in [
        ("disjoint", [1, 0, 0, 1]),
        ("prefix", [0, 1, 1, 0]),
        ("contemporary", [3, 2, 2, 3]),
        ("full", [2, 3, 3, 2]),
    ]:
        np.testing.assert_array_equal(res["tiny_" + arm][0, 0], values)


def test_paired_flip():
    d = dict(j=np.arange(80) % 4, g=np.array([0, 0, 1, 1]), day=np.arange(80) // 4)
    gen = np.random.default_rng(88)
    common = 3 + gen.random((2, 2, 80))
    methods = {name: common + 2 for name in ["lightgbm", "lear", "tiny_frozen", "mini_frozen"]}
    for m in ["tiny", "mini"]:
        for condition in ["disjoint", "prefix", "contemporary", "full"]:
            methods[m + "_" + condition] = common + (
                (-1 if condition == "full" else 1) if m == "tiny" else 0
            )
    out = compare("sense", d, methods, [103, 239], np.ones(80, bool), "all", draws=100)
    z = [
        r
        for r in out["flips"]
        if r["kind"] == "both_scales"
        and r["before_left"] == "tiny_disjoint"
        and r["after_left"] == "tiny_full"
    ]
    assert len(z) == 2 and all(
        r["supported"] and r["simultaneous"] and r["seed_fraction"] == 1 for r in z
    )
    np.testing.assert_allclose([r["movement"] for r in z], -2.0)
