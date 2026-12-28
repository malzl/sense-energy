import design as D
import numpy as np
import pytest
import torch


@pytest.fixture(scope="module", params=D.SOURCES)
def panel(request):
    return D.electricity(request.param)


def test_dates(panel):
    x, sc, j, g, day = panel
    assert x.shape == (len(j), 399) and np.isfinite(x).all() and (sc > 0).all()
    assert len(j) in (21966, 27120) and day.min() >= 0 and day.max() <= 356
    assert len(np.unique(j * 1000 + day)) == len(j)
    a = np.flatnonzero((j[1:] == j[:-1]) & (np.diff(day) == 1))[:200]
    np.testing.assert_array_equal(x[a, 48:], x[a + 1, :-48])  # consecutive days overlap by all but one day


@pytest.mark.parametrize("rep", range(D.REPS))
def test_folds(panel, rep):
    *_, j, g, day = panel
    grp = D.groups(day, rep)
    seen = np.zeros(len(day), int)
    for i in range(D.FOLDS):
        a, b = D.split(day, grp, i)
        assert not (a & b).any() and 0.5 < a.mean() < 1 - b.mean()
        gap = np.abs(np.unique(day[a])[:, None] - np.unique(day[b])).min()
        assert gap * 48 >= 399  # windows of 399 readings are disjoint
        seen += b
    assert (seen == 1).all()


def test_shares(panel):
    *_, j, g, day = panel
    u = D.rank(j, 2)
    n = np.bincount(j)
    for f in D.SHARES:
        kept = np.bincount(j[u < f], minlength=len(n))
        assert np.abs(kept - f * n).max() <= 0.5 + 1e-9
    assert not np.array_equal(u, D.rank(j, 1))


def test_order():
    ids = np.arange(10, 1000, 7)
    rows = D.order(ids, 3, 4, 32)
    for r in rows:
        assert np.array_equal(np.sort(r[r >= 0]), ids)
    s = D.stream(ids, 3, 40, 32)
    c = np.bincount(s.ravel(), minlength=1000)[ids]
    assert s.shape == (40, 32) and c.max() - c.min() <= 1


@pytest.mark.parametrize("arm", ["early", "late", "random", "windows", "early96", "windows_mixed"])
def test_batches(arm):
    x = torch.arange(6 * 399, dtype=torch.float32).view(6, 399)
    ids = np.array([[0, 5, 3, -1], [2, 2, 1, 4]])
    miss = D.missing(ids.shape, 11, arm)
    ctx = D.contexts(ids.shape, 11, arm)
    b = D.batches(x, ids, miss, arm, ctx)
    h, y = b[..., :351], b[..., 351:]
    for r, c in np.ndindex(ids.shape):
        last = 351 - miss[r, c]
        k = last if ctx is None else min(last, ctx[r, c])
        row = x[max(ids[r, c], 0)]
        assert torch.equal(h[r, c, 351 - k :], row[last - k : last]) and h[r, c, : 351 - k].isnan().all()
        got = y[r, c][y[r, c].isfinite()]
        if ids[r, c] < 0:
            assert not len(got)
        elif arm.startswith("windows"):
            assert torch.equal(got, row[last : last + 63]) and y[r, c, 63].isnan()
        else:
            assert torch.equal(got, row[351:]) and y[r, c, miss[r, c]] == row[351]


def test_contexts_are_mixed_evenly_and_leave_the_origins_unchanged():
    c = D.contexts((40, 100), 3, "windows_mixed")
    assert set(np.unique(c)) == set(D.CONTEXTS) and np.bincount(c.ravel())[list(D.CONTEXTS)].min() > 900
    assert D.contexts((2, 2), 3, "windows") is None and (D.contexts((2, 2), 3, "early96") == 96).all()
    assert np.array_equal(D.missing((40, 100), 3, "windows"), D.missing((40, 100), 3, "windows_mixed"))


def test_views():
    assert D.VIEWS[1] == (15, None) and D.VIEWS[16] == (0, None) and len(D.VIEWS) == 20
