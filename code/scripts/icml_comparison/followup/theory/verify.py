"""Small independent checks on the regression and K-task identities."""

import numpy as np
from pilot import fit, view
from rolling import fit as by_lead


def check():
    rng = np.random.default_rng(42)
    for k in (2, 3, 4, 8):
        for _ in range(100):
            m = rng.random((k, k))
            w = rng.dirichlet(np.ones(k))
            h = np.eye(k) - np.ones((k, k)) / k
            r = w @ m
            change = (w - 1 / k) @ h @ m @ h
            np.testing.assert_allclose(
                r - r[0], change - change[0] + m.mean(0) - m.mean(0)[0], atol=1.0e-12
            )
            diag = np.trace(m) / k
            off = (m.sum() - k * diag) / (k * (k - 1))
            assert np.isclose(m.mean() - diag, (k - 1) * (off - diag) / k)
    rows = 104
    raw = rng.normal(size=(rows, 399))
    args = raw, np.ones(rows), np.arange(rows)
    a = np.tile(np.arange(4), rows // 4)
    for kind in ("target", "issue"):
        data = view(args, kind)
        for t, shift in enumerate([0, 1, 7, 15]):
            modified = raw.copy()
            modified[:, 336 + shift :] += 123
            again = view((modified, args[1], args[2]), kind)
            np.testing.assert_allclose(again[0][:, t], data[0][:, t])
            np.testing.assert_allclose(again[2], data[2])
        fit(data, a, verify=True)
    by_lead(data, a, verify=True)
    print("K-task identities, timing and refit checks passed.")


if __name__ == "__main__":
    check()
