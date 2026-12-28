"""Numerical and temporal checks for the matched comparisons."""

import numpy as np
import pandas as pd
from common import OUT, ROOT
from kdd import aggr, prepare, scores
from kdd import load as kdd_source
from leaderboard import global_ranks, load


def test_leaderboard():
    data = load(OUT / "fev-6bd7352.tar.gz")
    ranks = global_ranks(data, "SQL")
    ref = pd.read_csv(
        ROOT
        / "results/experiments/icml_scout/literature/01_tsfm_frontier_data/fev_bench_standings_2026-12-15.csv"
    )
    v = ranks.merge(ref, on="model_name", validate="1:1")
    assert len(v) == 72
    np.testing.assert_array_equal(v.rank_leaderboard, v.rank_SQL_skill)
    np.testing.assert_allclose(v.leaderboard, v.SQL_skill_pct, atol=0.005)
    assert (v["flags"] == v.leakage_pct).all()


def test_kdd():
    raw = kdd_source()
    count = 16
    data = prepare(raw, count)
    x, y, *_ = data["30T", "native"]
    xx, yy, *_ = data["10T", "coarse_history"]
    np.testing.assert_array_equal(np.repeat(x, 3, axis=1), xx)
    np.testing.assert_allclose(aggr(yy), y, atol=0.00013, equal_nan=True)
    for freq in ["10T", "30T"]:
        np.testing.assert_array_equal(data[freq, "earlier"][1], data[freq, "native"][1])
        np.testing.assert_array_equal(data[freq, "short"][1], data[freq, "native"][1])
    # Editing every outcome after the first aligned origin cannot alter either forecast input.
    cut = raw["30T"][1][-960]
    for v, t, _ in raw.values():
        v[:, t >= cut] = 1.0e7
    changed = prepare(raw, count)
    for key in data:
        if key[1] == "start_later":
            continue
        np.testing.assert_array_equal(data[key][0][:count], changed[key][0][:count])


def test_common_score():
    rng = np.random.default_rng(451)
    y = rng.normal(size=(8, 96))
    q = np.sort(rng.normal(size=(8, 96, 9)), axis=2)
    nn = np.ones(8)
    fine = scores(np.repeat(q, 3, axis=1), np.repeat(y, 3, axis=1), nn)
    coarse = scores(q, y, nn)
    for name in coarse:
        np.testing.assert_allclose(fine[name], coarse[name], atol=1.0e-10)
    p = np.repeat(q, [3, 2, 2, 2, 2, 2, 2, 2, 3], axis=2)
    reference = (
        np.abs(p - y[:, :, None]).mean(2)
        - 0.5 * np.abs(p[:, :, :, None] - p[:, :, None, :]).mean((2, 3))
    ).sum(1)
    np.testing.assert_allclose(fine["crps_sum"], reference)


def test_hourly_panels():
    from proenfo import SOURCES, pack, prepare

    x = prepare()
    assert x["x"].shape == (570, 384) and x["y"].shape == (570, 56)
    for name, (n, k) in SOURCES.items():
        subset = x["source"] == name
        assert subset.sum() == n * k
        assert len(np.unique(x["series"][subset])) == n
        assert len(np.unique(x["issue"][subset])) == k
    stream = np.arange(1, 1 + 2 * 1000).reshape(2, -1)
    probe = pack(stream, 3)
    assert np.all(probe["x"][:, -1] + 2 == probe["y"][:, 0])
    edited = stream.copy()
    edited[:, -3 * 168 :] = -100
    after = pack(edited, 3)
    np.testing.assert_array_equal(probe["x"][:2], after["x"][:2])
    np.testing.assert_array_equal(probe["scale"], after["scale"])
