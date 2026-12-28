"""Exact ranks and additional LPs for equally spaced supports."""

from itertools import combinations_with_replacement, product

import numpy as np
import pandas as pd
import sympy as sp
from projection_synthetic import DEST, bounds, functionals, queries


def exact_rank(K):
    x = np.arange(K)
    triangle = np.array(list(combinations_with_replacement(x, 2)))
    full = np.array(list(product(x, repeat=2)))

    def ordinary(z):
        return [z.min(1), z.max(1), z.sum(1)]

    def nullity(z, features):
        design = np.zeros((len(z), 0), np.int64)
        for f in features:
            design = np.column_stack([design, (f[:, None] == np.unique(f)).astype(int)])
        return len(z) - sp.Matrix(design).rank()

    un = ordinary(triangle)
    absolute = np.diff(triangle, axis=1).ravel()
    ordered = ordinary(full) + [full[:, 0], full[:, 1]]
    delta = np.diff(full, axis=1).ravel()
    a = nullity(triangle, un)
    b = nullity(triangle, un + [absolute])
    c = nullity(full, ordered)
    e = nullity(full, ordered + [np.abs(delta)])
    f = nullity(full, ordered + [delta])

    def dim(n):
        return max(n, 0) * (n + 1) // 2

    assert a == dim(K - 4) and b == dim(K - 5)
    assert c == a + dim(K - 2) and e == b + dim(K - 2) and f == b + dim(K - 3)
    return dict(
        levels=K, unordered=a, unordered_increment=b, ordered=c, ordered_abs=e, ordered_signed=f
    )


def five_level():
    rows = []
    for h in [2, 4]:
        x = np.array(list(product(np.arange(5), repeat=h)))
        p = 0.2 * np.prod(0.8 * (np.diff(x, axis=1) % 5 == 1) + 0.04, axis=1)
        assert np.isclose(p.sum(), 1.0)
        if h == 2:
            u = [x[:, 0], x[:, 1], x.sum(1), x.max(1), x.min(1)]
            jump = np.abs(x[:, 1] - x[:, 0])

            def design(forms):
                return np.column_stack([f[:, None] <= np.arange(f.max()) for f in forms]).astype(
                    float
                )

            sets = [("windows", design(u)), ("increments", design([*u, jump]))]
            targets = {
                "mean": jump,
                "second_moment": jump**2,
                "parity": jump % 2,
                "probability_at_least_three": (jump >= 3).astype(float),
            }
        else:
            sets = [
                (key, q) for key, q, _ in queries(x) if key in ("windows", "increments", "ramp")
            ]
            targets = functionals(x)
        for family, B in sets:
            for outcome, values in targets.items():
                rows.append(dict(horizon=h, family=family, target=outcome, **bounds(B, p, values)))
    df = pd.DataFrame(rows)
    assert (df.groupby(["horizon", "target"], sort=False).width.diff().dropna() <= 1e-7).all()
    return df


if __name__ == "__main__":
    DEST.mkdir(parents=True, exist_ok=True)
    table = pd.DataFrame([exact_rank(k) for k in range(2, 11)])
    print(table.to_string(index=False), flush=True)
    table.to_csv(DEST / "exact_ranks.csv", index=False)
    grid = five_level()
    print(grid.round(7).to_string(index=False))
    grid.to_csv(DEST / "five_level.csv", index=False)
