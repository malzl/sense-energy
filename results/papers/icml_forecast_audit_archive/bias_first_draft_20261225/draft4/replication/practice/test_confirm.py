import confirm as C
import design as D
import numpy as np
import pytest
import torch


@pytest.fixture(scope="module", params=C.FOLDER)
def sets(request):
    return C.data(request.param)


def test_periods(sets):
    x, sc, j, day = sets["train"]
    f, _, jf, df = sets["later"]
    assert np.isfinite(x).all() and np.isfinite(f).all() and (sc > 0).all()
    assert day.min() == 9 and day.max() == 364 and df.min() == 374
    assert len(np.unique(j * 1000 + day)) == len(day) and set(jf) <= set(j)
    k = np.flatnonzero((j[1:] == j[:-1]) & (np.diff(day) == 1))[:100]
    np.testing.assert_array_equal(x[k, 24:], x[k + 1, :-24])


@pytest.mark.parametrize("rep", range(4))
def test_no_shared_reading(sets, rep):
    day = sets["train"][3]
    g = D.groups(day - C.FIRST, 100 + rep)
    seen = np.zeros(len(day), int)
    for k in range(5):
        a, b = C.split(day, g, k)
        gap = np.abs(np.unique(day[a])[:, None] - np.unique(day[b])).min()
        # Longest span: 44 hours before midnight, 168 of history, 24 of target.
        assert gap * 24 >= max(C.GRID) + C.CTX + C.H and not (a & b).any() and a.mean() > 0.3
        seen += b
    assert (seen == 1).all()


def test_inputs():
    x = torch.arange(3 * 240.0).view(3, 240)
    h = C.inputs(x, torch.tensor([8, 0, 5]))
    for i, m in enumerate((8, 0, 5)):
        assert torch.equal(h[i], x[i, 216 - m - 168 : 216 - m])
    r = C.origins((400, 128), 3, "random")
    assert r.min() == 0 and r.max() == 8 and abs(np.bincount(r.ravel()) / r.size - 1 / 9).max() < 0.01
    assert (C.origins((2, 3), 0, "early") == 8).all() and (C.origins((2, 3), 0, "late") == 0).all()
