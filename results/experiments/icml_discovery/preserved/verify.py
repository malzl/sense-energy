"""Independent checks for the law of peaks and the constrained reordering."""

import itertools
from repair import *


def verify():
    rng = np.random.default_rng(413)
    trials = 0
    for m in range(2, 8):
        for j in range(32):
            values = rng.integers(0, 7, m)
            x = rng.normal(size=m)
            cap = values + rng.integers(-2, 6, m)
            got = assign(values, x, cap)
            fixed = values >= cap
            assert np.array_equal(got[fixed], values[fixed]) and np.all(got[~fixed] < cap[~fixed])
            best = np.inf
            for z in itertools.permutations(values[~fixed]):
                z = np.array(z)
                if np.all(z < cap[~fixed]):
                    best = min(best, ((z - x[~fixed]) ** 2).sum())
            np.testing.assert_allclose(((got[~fixed] - x[~fixed]) ** 2).sum(), best)
            trials += 1
    print(trials, "exhaustive assignment checks")
    d = np.array(list(itertools.product(range(4), repeat=4)), dtype=float)
    for c in (0.0, 0.5, 1.0, 2.0, 3.0, 5.0):
        b = np.maximum(d, (d.max(1) - c)[:, None])
        v = np.vstack([d, rng.random((200, 4)) * 4])
        t = v.min(1)
        u = np.minimum(c, v - t[:, None])
        for z, r, w in zip(v, t, u):
            assert np.array_equal((b <= z).all(1), np.maximum(d - w, 0).max(1) <= r)
        u = np.full((4, 4), c)
        np.fill_diagonal(u, 0)
        np.testing.assert_array_equal(np.maximum(d[:, None] - u, 0).max(2), b)
        x = rng.integers(0, 9, (15, 28, 48)).astype(float) / 4
        for p in laws(x, c, 192):
            checked(p, x, c, True)
        for k in (0.0, 3.0, 12.0):
            p = step(x, x.max(2) - c, k, 1, x)
            before = np.sum(np.diff(x, axis=2) ** 2, axis=(1, 2))
            after = np.sum(np.diff(p, axis=2) ** 2, axis=(1, 2)) + k * ((x - p) ** 2).sum((1, 2))
            assert np.all(after <= before + 1.0e-10)
    print(
        "Verified clipped vectors, CDF identities, tied peaks, capped windows, fixed schedules and roughness"
    )


if __name__ == "__main__":
    verify()
