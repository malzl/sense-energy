import itertools

import design as D
import numpy as np
import pytest
import trees as T


@pytest.fixture(scope="module", params=D.SOURCES)
def data(request):
    return T.panel(request.param)


def test_features(data):
    long, sc, j, g, day, cal = data
    pick = np.random.default_rng(0).choice(len(j), 40, replace=False)
    a, y, unit = T.features(long[pick], cal[pick], D.LAG)
    b, y2, _ = T.features(long[pick], cal[pick], 0)
    np.testing.assert_array_equal(y, y2)
    a, b, y = a.reshape(40, 48, -1), b.reshape(40, 48, -1), y.reshape(40, 48)
    x = D.electricity({21966: "sense"}.get(len(j), "uci"))[0][pick]
    np.testing.assert_allclose(y * unit[:, None], x[:, 351:], rtol=1e-5)
    np.testing.assert_allclose(unit, x[:, :336].mean(1), rtol=1e-5)
    # Yesterday's reading at the same half hour is known at 16:30 only up to 16:00.
    np.testing.assert_allclose(b[:, :, 0] * unit[:, None], x[:, 303:351], rtol=1e-5)
    np.testing.assert_allclose(a[:, :33, 0] * unit[:, None], x[:, 303:336], rtol=1e-5)
    np.testing.assert_allclose(a[:, 33:, 0] * unit[:, None], x[:, 288:303], rtol=1e-5)
    np.testing.assert_allclose(a[:, 0, 13] * unit, x[:, 335], rtol=1e-5)
    np.testing.assert_allclose(b[:, 0, 13] * unit, x[:, 350], rtol=1e-5)
    np.testing.assert_allclose(a[:, 0, 7] * unit, x[:, 332:336].mean(1), rtol=1e-5)
    np.testing.assert_allclose(b[:, 0, 9] * unit, x[:, 303:351].mean(1), rtol=1e-5)
    assert (a[:, :, 14] == np.arange(48)).all() and (a[:, 0, 15:] == cal[pick]).all()


def test_no_later_reading(data):
    """Changing readings after the forecast origin leaves the features unchanged."""
    long, *_, cal = data
    x = long[:30].copy()
    a = T.features(x, cal[:30], D.LAG)[0]
    x[:, -48 - 15 :] = 1e6
    np.testing.assert_array_equal(a, T.features(x, cal[:30], D.LAG)[0])
    x = long[:30].copy()
    b = T.features(x, cal[:30], 0)[0]
    x[:, -48:] = 1e6
    np.testing.assert_array_equal(b, T.features(x, cal[:30], 0)[0])


def test_calendar(data):
    *_, j, g, day, cal = data
    d = {}
    for k, w in zip(day, cal[:, 0], strict=True):
        assert d.setdefault(k, w) == w
    keys = sorted(d)
    assert all((d[b] - d[a]) % 7 == (b - a) % 7 for a, b in itertools.pairwise(keys))
    assert cal[:, 1].min() == 0 and cal[:, 1].max() == 11
