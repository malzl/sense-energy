"""Cross-check interval extrema against an independent LP over all cell sequences."""

import itertools

import numpy as np
from check import paths
from quantile_bounds import LIB, clip
from scipy.optimize import linprog


def check():
    rng = np.random.default_rng(413)
    count = 0
    for t, n, m in [(2, 5, 4), (3, 3, 7), (4, 3, 2), (5, 2, 6)]:
        idx = np.asarray(list(itertools.product(range(n), repeat=t)))
        d = np.abs(np.arange(t)[None, :] - np.arange(t)[:, None])
        mask = d > 0
        for rep in range(10):
            z = np.sort(rng.integers(-4, 7, size=(t, n + 1)).astype(float))
            if rep % 2:
                z[:, -1] = np.inf
                z[:, 0] = -np.inf
            lo = np.ascontiguousarray(z[:, :-1])
            hi = np.ascontiguousarray(z[:, 1:])
            a = lo[np.arange(t)[None], idx]
            b = hi[np.arange(t)[None], idx]
            # Minimum feasible Lipschitz constant of a path crossing the chosen cells.
            rlow = (a[:, :, None] - b[:, None, :])[:, mask] / d[mask]
            rlow = rlow.max(1).clip(min=0)
            rhigh = np.maximum(a[:, :-1] * -1 + b[:, 1:], b[:, :-1] - a[:, 1:]).max(1)
            r = np.arange(0.0, 10.0, 0.5) + 0.2
            # Include support atoms as well, safely away from roundoff.
            r = np.unique(
                np.r_[
                    r,
                    np.nextafter(np.unique(np.r_[rlow, rhigh[np.isfinite(rhigh)]]), np.inf)
                    + 1.0e-10,
                ]
            )
            l = np.empty(len(r), np.int32)
            u = l.copy()
            LIB.bounds(t, n, lo, hi, len(r), r, l, u)
            A, b, _ = paths(lo.clip(-10, 10))
            for k, th in enumerate(r):
                for sign, target, values in [(1, l[k], rhigh), (-1, u[k], rlow)]:
                    lp = linprog(
                        sign * (values <= th).astype(float),
                        A_eq=A,
                        b_eq=b,
                        bounds=(0, None),
                        method="highs",
                    )
                    assert lp.success
                    np.testing.assert_allclose(lp.fun, sign * target / n, atol=1.0e-8)
            x = rng.uniform(0.0, 9.0, size=(1, m))
            x.sort()
            s, p, w = clip(lo[None], hi[None], x)
            ref = (x.T <= r).mean(0)
            result = (p[0, :, None] <= r) * w[:, None]
            np.testing.assert_allclose(result.sum(0), np.clip(ref, l / n, u / n), atol=1.0e-8)
            count += 1
    print("Cell LP checks passed:", count, "instances")


if __name__ == "__main__":
    check()
