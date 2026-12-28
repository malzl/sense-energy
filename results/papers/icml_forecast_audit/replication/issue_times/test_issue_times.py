"""Checks on the released scores. No private observations or checkpoints are read."""

from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
from reproduce import TABLES, balanced, compare, later_intervals, validate
from timing_design import BLOCKS, MODES, SEEDS, TIMES, assign, layout, reassign


def test_history_and_forecast_indices():
    x = np.arange(399, dtype="f")[None, :]
    for mode in MODES:
        obs, offset = layout(x, mode)
        for k, size in enumerate([336, 337, 343, 351]):
            changed = x.copy()
            changed[:, size:] = 1.0e4
            np.testing.assert_equal(layout(changed, mode)[0][:, k], obs[:, k])
            left = 0 if mode.startswith("target") else 351 - size
            expected = np.full(351, np.nan)
            expected[left : left + size] = x[0, :size]
            np.testing.assert_equal(expected, obs[0, k])
            first = size if mode.endswith("lead") else 351
            assert 0 <= offset[k] <= 16
            np.testing.assert_array_equal(np.arange(48) + offset[k] + first, np.arange(351, 399))


def test_discrete_crps_and_target():
    torch = pytest.importorskip("torch")
    from fit import data, score

    x = np.arange(2 * 399, dtype="f").reshape(2, 399)
    z = np.arange(-4, 5, dtype="f")
    mass = np.array([0.15] + [0.10] * 7 + [0.15])
    exact = abs(z) @ mass - 0.5 * mass @ abs(z[:, None] - z) @ mass
    scale = np.array([20.0, 30.0])
    for mode in MODES:
        ds = data((x, scale, None), mode, "cpu")
        np.testing.assert_equal(ds[1].numpy(), x[:, 351:])
        heads = []
        for n in [336, 337, 343, 351]:
            start = n if mode.endswith("lead") else 351
            q = x[:, start, None, None] + z[None, :, None] + np.arange(64)
            heads.append(torch.as_tensor(q))

        class Fake:
            def eval(self):
                return self

            def __call__(self, context, heads=heads):
                return SimpleNamespace(quantile_preds=heads.pop(0))

        result = score(Fake(), ds)
        np.testing.assert_allclose(result * scale[:, None] / 100, exact, atol=0.0002)


def test_group_assignment():
    for source, n in BLOCKS.items():
        for seed in SEEDS:
            z, h = assign(4 * n, seed)
            a, f = reassign(4 * n, seed)
            np.testing.assert_array_equal(h, f)
            assert np.all(np.sort(z.reshape(-1, 4), axis=1) == np.arange(4))
            assert np.all(np.ptp(h.reshape(-1, 4), axis=1) == 0)
            assert set((z != a).reshape(-1, 4).sum(axis=1)) == {0, 3}
            assert np.all((z == a) | (a == 0))
            np.testing.assert_equal(
                np.bincount(a),
                [1132, 160, 160, 160] if source == "sense" else [1344, 192, 192, 192],
            )
            for i in range(4):
                np.testing.assert_allclose(
                    np.bincount(a[f != i]) / sum(f != i), [0.7, 0.1, 0.1, 0.1], atol=0.005
                )


def test_balanced_results():
    raw = pd.read_csv(TABLES / "balanced.csv")
    validate(raw, False, list(BLOCKS))
    rates, means, cells = balanced(raw)
    assert len(cells) == 384 and len(rates) == 72
    for (source, mode, e), g in raw.groupby(["source", "mode", "epoch"]):
        idx = (means.source == source) & (means["mode"] == mode) & (means.epoch == e)
        b = means[idx].iloc[0]
        diagonal = g.assigned == g.evaluated

        def pooled(t):
            return np.average(t.crps, weights=t.n)

        for col, mask in [("diag", diagonal), ("other", ~diagonal)]:
            v = pooled(g[mask & ~g.used]) - pooled(g[mask & g.used])
            np.testing.assert_allclose(v, b[col], atol=1.0e-10)
        if e == 16:
            last = g.drop_duplicates(["seed", "fold", "evaluated"])
            assert len(last) == 48
            np.testing.assert_allclose(b.later, last.later.mean())
    t = means[means.epoch == 16].set_index(["source", "mode"])
    for src, expected in [("sense", [78.311, 0.965]), ("uci", [80.821, 1.080])]:
        v = t.loc[(src, "target_clock"), ["gap", "later"]]
        u = t.loc[(src, "issue_lead"), ["gap", "later"]]
        np.testing.assert_allclose(100 * (1 - v / u), expected, atol=0.001)


def test_invalid_aggregate_rejected():
    raw = pd.read_csv(TABLES / "balanced.csv")
    raw.loc[1, "n"] += 1
    with pytest.raises(AssertionError):
        validate(raw, False, list(BLOCKS))


def test_unequal_share_comparison():
    old = pd.read_csv(TABLES / "balanced.csv")
    new = pd.read_csv(TABLES / "early.csv")
    validate(new, True, list(BLOCKS))
    q = compare(old, new)["early_comparisons"]
    assert len(q) == 24
    for (s, m, e), g in new.groupby(["source", "mode", "epoch"]):
        t = q[(q.source == s) & (q["mode"] == m) & (q.epoch == e) & (q.fit == "refitted")].iloc[0]
        for col, used in [("used", True), ("withheld", False)]:

            def pooled(time, g=g, used=used):
                v = g[(g.used == used) & (g.evaluated == time)]
                return np.average(v.crps, weights=v.n)

            np.testing.assert_allclose(
                t[col], 100 * (1 - pooled("00:00") / pooled("16:30")), atol=1.0e-10
            )
        np.testing.assert_allclose(t.withheld - t.used, t.difference)


def test_weighted_scores_and_later_dates():
    """Compute each reported percentage directly from fold means and counts."""
    old = pd.read_csv(TABLES / "balanced.csv")
    new = pd.read_csv(TABLES / "early.csv")
    result = compare(old, new)["early_comparisons"]
    for row in result.query("epoch == 16").itertuples():
        frame = old if row.fit == "reweighted" else new
        g = frame[(frame.source == row.source) & (frame["mode"] == row.mode) & (frame.epoch == 16)]
        # Each later score is repeated on several rows of the fold table.
        later = g.drop_duplicates(["seed", "fold", "evaluated"])
        assert len(later) == 48
        mean = later.groupby("evaluated").later.mean()
        np.testing.assert_allclose(row.later, 100 * (1 - mean["00:00"] / mean["16:30"]))
        if row.fit == "reweighted":
            counts = [1132, 160, 160, 160] if row.source == "sense" else [1344, 192, 192, 192]
            w = g.n * g.assigned.map(dict(zip(TIMES, counts, strict=True)))
            for keep, gain in [(False, row.withheld), (True, row.used)]:
                scores = []
                for time in ("16:30", "00:00"):
                    idx = (g.used == keep) & (g.evaluated == time)
                    scores.append(np.average(g.crps[idx], weights=w[idx]))
                np.testing.assert_allclose(gain, 100 * (1 - scores[1] / scores[0]))


def test_paired_later_intervals():
    raw = pd.read_csv(TABLES / "balanced.csv")
    rates, _, _ = balanced(raw)
    result = later_intervals(rates).set_index("source")
    # Three independent assignments, not each of the four overlapping training folds.
    assert result.loc[["sense", "uci"], "count"].tolist() == [3, 3]
    assert result.loc[["sense", "uci"], "positive"].tolist() == [3, 2]
    np.testing.assert_allclose(
        result.loc[["sense", "uci"], ["mean", "lower", "upper"]],
        [[0.100, -0.029, 0.230], [0.094, -0.265, 0.454]],
        atol=0.0005,
    )
