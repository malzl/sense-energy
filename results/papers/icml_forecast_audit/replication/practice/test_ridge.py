import numpy as np
import ridge as R


def test_deletion_matches_refits():
    rng = np.random.default_rng(3)
    a, y = rng.normal(size=(4, 30, 12)), rng.normal(size=(30, 5))
    a[1:] += 0.7 * a[:1]
    g, b = R.fit(a[1], y, 0.8)
    r, e, h = R.closed(a, y, 1, g, b)
    np.testing.assert_allclose(r, y - a @ b)
    for k in range(15):
        keep = np.arange(30) // 2 != k
        _, c = R.fit(a[1, keep], y[keep], 0.8)
        np.testing.assert_allclose(e[:, ~keep], y[~keep] - a[:, ~keep] @ c, rtol=1e-9)
    np.testing.assert_allclose(h[1], np.diag(a[1] @ g @ a[1].T))


def test_single_deletion_formula():
    """The formula printed in the paper: optimism = 2 h e(t) e(s) - h^2 e(s)^2."""
    rng = np.random.default_rng(4)
    x, z, y = rng.normal(size=(20, 6)), rng.normal(size=(20, 6)), rng.normal(size=20)
    g, b = R.fit(x, y[:, None], 0.5)
    for i in range(20):
        keep = np.arange(20) != i
        c = R.fit(x[keep], y[keep, None], 0.5)[1][:, 0]
        es, et = y[i] - x[i] @ c, y[i] - z[i] @ c
        h = z[i] @ g @ x[i]
        rt = y[i] - z[i] @ b[:, 0]
        np.testing.assert_allclose(et**2 - rt**2, 2 * h * et * es - h**2 * es**2, atol=1e-10)


def test_inputs():
    rng = np.random.default_rng(5)
    x = rng.normal(size=(6, 399)).cumsum(1)
    for fixed in (False, True):
        p, y = R.inputs(x, 336, fixed, np.arange(6))
        q, w = R.inputs(x, 351, fixed, np.arange(6))
        np.testing.assert_array_equal(y, w)
        if fixed:
            np.testing.assert_array_equal(p[:, :336], q[:, :336])
            assert (p[:, 336:351] == 0).all() and (q[:, 336:351] != 0).all()
        else:
            np.testing.assert_allclose(p[:, 15:335], q[:, :320])
