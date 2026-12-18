"""CPU-only synthetic tests. Run with CUDA_VISIBLE_DEVICES=0 for event_transfer's import guard."""

from types import SimpleNamespace

import numpy as np
import pandas as pd
import profile_budget as budget
import profile_events as events
import profile_layout as layout
import profile_memory as memory
import profile_pairing as pairing
import profile_support as support
import pytest
from event_transfer import mixture_gap, score


def pairwise_crps(x, target, weights):
    """Direct weighted score, including both orderings and self pairs."""
    first = np.abs(x - target).mean(axis=-1)
    second = np.abs(x[:, None] - x[None, :]).mean(axis=-1)
    return 100 * (weights @ first - 0.5 * weights @ second @ weights)


def test_score_and_finite_subpanels():
    rng = np.random.default_rng(42)
    x = rng.normal(size=(11, 48))
    y = rng.random(48)
    expected = pairwise_crps(x.clip(0), y, np.full(len(x), 1 / len(x)))
    np.testing.assert_allclose(events.score(x, y), expected)
    budget.verify()


def test_weekday_features_ignore_weekend_values(monkeypatch):
    dates = pd.date_range("2025-01-08", periods=8)
    holiday = np.arange(8) == 7
    weekend = dates.dayofweek >= 5
    values = np.random.default_rng(61).uniform(1, 3, size=(8, 3, 48))
    values[~weekend & ~holiday, 0, 0] = np.nan  # No weekday observation for this slot.
    values[0, 1, 2] = np.nan
    values[weekend, 2] = np.nan  # Ineligible even for the weekday-only comparison.
    monkeypatch.setattr(events, "panel", lambda _: (dates, values, np.arange(3), holiday))
    before = events.dataset("sense", weekdays_only=True)
    values[weekend] *= 500
    after = events.dataset("sense", weekdays_only=True)
    full = events.dataset("sense")
    np.testing.assert_array_equal(before["j"], [0, 1])
    assert before["x"].shape == (2, 5, 48)
    np.testing.assert_array_equal(before["x"][0, :, 0], np.ones(5))
    for key in ("i", "j", "g", "dow", "test"):
        np.testing.assert_array_equal(before[key], full[key])
    for key in ("x", "y", "work", "profile", "rough"):
        np.testing.assert_array_equal(before[key], after[key])
    # Reporting stays on the full week's scale even though prediction uses weekdays alone.
    assert not np.allclose(before["score_multiplier"], after["score_multiplier"])
    np.testing.assert_allclose(after["y"] * after["score_multiplier"][:, None], full["y"])


@pytest.fixture
def history():
    # Sites 0 and 1 belong to the target trust. Sixteen other sites span four past events.
    rng = np.random.default_rng(21)
    site = np.r_[np.tile(np.arange(18), 4), 0, 2]
    day = np.r_[np.repeat([20, 40, 60, 80], 18), 365, 400]
    x = rng.uniform(0.5, 1.5, size=(len(site), 7, 48))
    return dict(
        i=day,
        j=site,
        g=site // 2,
        test=day == 365,
        x=x,
        y=rng.uniform(0.3, 1.3, size=(len(site), 48)) + 0.3 * (site >= 10)[:, None],
        contrast=site.astype(float),
        profile=x.mean(axis=1),
        off=x[:, 5:].mean(axis=1),
        sun=x[:, 6],
        sat=x[:, 5],
        base=x.mean(axis=1),
        sigma=x.std(axis=1),
    )


def test_comparisons_exclude_target_trust_and_later_events(history):
    ids, original = events.comparisons(history)
    (q,) = ids
    eligible = (history["i"] < 365) & (history["g"] != 0)
    expected = events.score(history["y"][eligible], history["y"][q])
    np.testing.assert_allclose(original["pool"], expected)
    history["y"][~eligible & ~history["test"]] = 1e5
    _, changed = events.comparisons(history)
    assert original == changed


@pytest.mark.parametrize("mode", ["level", "off"])
def test_finite_mixture_scores_and_holdout(history, mode):
    table = budget.panel_risk(history, mode)
    result = table[table.reference == "pool_all"].set_index("model")
    values = history["y"] if mode == "level" else history["y"] - history["off"]
    target = values[history["test"]][0]
    eligible = (history["i"] < 365) & (history["j"] >= 2)
    donors = values[eligible]
    # The target is below the median. Sites 2 through 9 are the lower half of donors.
    matched = history["j"][eligible] < 10
    fitted = result.loc["contract", "weight"]
    for name, w in (("pool_all", 0), ("match_all", 1), ("equal", 0.5), ("contract", fitted)):
        weights = (1 - w) / len(donors) + w * matched / matched.sum()
        expected = pairwise_crps(donors, target, weights)
        np.testing.assert_allclose(result.loc[name, "crps"], expected, atol=1e-10)


@pytest.fixture
def queries(history):
    # At day 400, an event on day 42 has its whole preceding week in the window.
    # Day 41 falls just outside. The second target has no local event history.
    d = {k: v[np.r_[0:73, 72, 73]].copy() for k, v in history.items()}
    d["i"] = np.r_[np.repeat([41, 42, 60, 80], 18), 400, 400, 450]
    d["j"][-2], d["g"][-2] = 18, 9
    d["test"] = d["i"] == 400
    ids = np.flatnonzero(d["test"])
    d["profile"][d["j"] == 0] = np.array([0, 0.1, 0.3, 0.4, 0])[:, None]
    return d, ids


def test_support_exclusions_and_date_preserving_shuffle(queries):
    d, ids = queries
    fold = support.folds(d)
    match, random, shuffled, previous = support.choose(d, ids, 1401)
    np.testing.assert_array_equal(previous, [3 * 18, -1])
    np.testing.assert_array_equal(match, support.choose(d, ids, 1402)[0])
    np.testing.assert_array_equal(d["i"][match], d["i"][shuffled])
    assert (match != shuffled).all()
    for selected in (match, random, shuffled):
        assert selected.shape == (2, 4)
        assert (d["i"][selected] < d["i"][ids, None]).all()
        assert (d["g"][selected] != d["g"][ids, None]).all()
        assert (fold[selected] != fold[ids, None]).all()
        assert all(len(set(row)) == 4 for row in selected)
    for r, q in enumerate(ids):
        assert len(set(d["j"][random[r]])) == 4
        eligible = np.flatnonzero((d["i"] < 400) & (fold != fold[q]))
        closest = {}
        for ix in sorted(
            eligible, key=lambda ix: np.linalg.norm(d["profile"][ix] - d["profile"][q])
        ):
            closest.setdefault(d["j"][ix], ix)
        np.testing.assert_array_equal(match[r], list(closest.values())[:4])


def test_memory_inclusive_window_and_peer_fallback(queries):
    d, ids = queries
    fold = support.folds(d)
    data, picks, counts = memory.memory(d, ids)
    np.testing.assert_array_equal(counts, [3, 0])
    for r, q in enumerate(ids):
        peers = np.flatnonzero((d["i"] >= 42) & (d["i"] < 400) & (fold != fold[q]))
        assert (d["g"][peers] != d["g"][q]).all()
        expected = dict(peer=peers, own=[18, 36, 54], recent=[54], nearest=[18])
        for name, rows in expected.items():
            if r == 1:
                rows = peers
            idx = picks[name][r]
            assert data["i"][idx] == d["i"][rows].max()
            for key in ("x", "y"):
                np.testing.assert_allclose(data[key][idx], d[key][rows].mean(axis=0))


def test_pairing_preserves_both_sets_and_uses_every_pair_once(queries, monkeypatch):
    d, ids = queries
    calls = []

    def capture(pipe, data, targets, selected, labels=None, **kwargs):
        np.testing.assert_array_equal(targets, ids)
        if selected.shape[1]:
            calls.append(
                (data, selected.copy(), selected.copy() if labels is None else labels.copy())
            )
        return np.broadcast_to([0.0, 1.0, 2.0], (len(ids), 48, 3)), np.array([0.3, 0.4, 0.3])

    monkeypatch.setattr(pairing, "dataset", lambda _: d)
    monkeypatch.setattr(pairing, "predict", capture)
    pairing.trial(SimpleNamespace(quantiles=[0.1, 0.5, 0.9]), "synthetic")
    assert len(calls) == 11
    fold = support.folds(d)
    for r, q in enumerate(ids):
        past = np.flatnonzero((d["i"] < 400) & (fold != fold[q]))
        assert (d["g"][past] != d["g"][q]).all()
        day = d["i"][calls[0][1][r, 0]]
        eligible = past[d["i"][past] == day]
        for start in (0, 5):
            original = calls[start][1][r]
            assert len(set(d["j"][original])) == 4
            assert set(original) <= set(eligible)
            if start == 5:
                dist = np.linalg.norm(d["profile"][eligible] - d["profile"][q], axis=1)
                assert set(original) == set(eligible[dist.argsort()[:4]])
            permutations = []
            for shift, (_, x, y) in enumerate(calls[start : start + 4]):
                np.testing.assert_array_equal(x[r], original)
                np.testing.assert_array_equal(np.sort(y[r]), np.sort(original))
                assert ((y[r] == original) == (shift == 0)).all()
                permutations.append(y[r])
            # Each individual history sees each outcome exactly once across the four runs.
            for col in np.array(permutations).T:
                np.testing.assert_array_equal(np.sort(col), np.sort(original))
        for index, src in ((4, calls[0][1][r]), (9, calls[5][1][r]), (10, past)):
            data, selected, labels = calls[index]
            row = selected[r, 0]
            assert row == labels[r, 0] and data["i"][row] == d["i"][src].max()
            for key in ("x", "y"):
                np.testing.assert_allclose(data[key][row], d[key][src].mean(axis=0))


@pytest.mark.parametrize("k", [2, 4])
def test_layout_uses_complete_grids_outside_target_trust(queries, k):
    d, ids = queries
    grids = layout.grids(d, np.random.default_rng(42), ids, k)
    assert grids.shape == (2, k, k)
    for idx, grid in zip(ids, grids, strict=True):
        assert len(np.unique(grid)) == k**2
        assert (d["g"][grid] != d["g"][idx]).all()
        sites, days = d["j"][grid], d["i"][grid]
        assert (sites == sites[:, :1]).all() and len(np.unique(sites)) == k
        assert (days == days[:1]).all()
        np.testing.assert_array_equal(np.sort(days[0]), [41, 42, 60, 80][-k:])


@pytest.mark.parametrize("n_peer", [1, 2, 3])
def test_mixture_identity_per_outcome(n_peer):
    # Include repeated support points, unequal masses, identical components and a batch boundary.
    rng = np.random.default_rng(182)
    a, b = np.sort(rng.integers(0, 5, size=(2, 101, 1, 3)), axis=-1).astype(float)
    b[0] = a[0]
    y = rng.uniform(-1, 6, size=(len(a), 1))
    wt = np.array([0.2, 0.45, 0.35])
    w = n_peer / 4
    combined = np.r_[(1 - w) * wt, w * wt]
    direct = [
        pairwise_crps(np.concatenate([x, z], axis=1).T, target, combined)
        for x, z, target in zip(a, b, y, strict=True)
    ]
    identity = (1 - w) * score(a, y, wt) + w * score(b, y, wt) - w * (1 - w) * mixture_gap(a, b, wt)
    np.testing.assert_allclose(identity, direct, atol=1e-10)
    # Repeat each scalar across the 48 slots so the daily average cannot hide offsetting errors.
    q = np.stack([a] * (4 - n_peer) + [b] * n_peer, axis=1)
    pooled = layout.pool_score(q.repeat(48, axis=2), y.repeat(48, axis=1), wt)
    np.testing.assert_allclose(pooled, direct, atol=1e-10)


def test_signature_uses_only_completed_days_and_matches_ols():
    from profile_signature import background

    x = np.random.default_rng(4332).uniform(0.01, 2, (7, 7, 48))
    t = np.arange(8 * 48)
    X = np.column_stack([np.eye(48)[t % 48], t])
    y = np.stack([np.roll(a, -k, axis=0).ravel() for k, a in enumerate(x)]).T
    fit = np.linalg.lstsq(X[:-48], y, rcond=None)[0]
    np.testing.assert_allclose(background(x, np.arange(7)), (X[-48:] @ fit).T, atol=1e-10)


def test_repeated_pairings_change_all_links_and_preserve_margins():
    from profile_replication import DERANGEMENTS, reassign

    z = np.arange(4000).reshape(1000, 4)
    changed = reassign(z, 2631)
    np.testing.assert_array_equal(changed, reassign(z, 2631))
    np.testing.assert_array_equal(np.sort(changed, axis=1), z)
    assert (z != changed).all()
    assert len(set(map(tuple, DERANGEMENTS))) == 9
    assert set(map(tuple, changed % 4)) == set(map(tuple, DERANGEMENTS))
