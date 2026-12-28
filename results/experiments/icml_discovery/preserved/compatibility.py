"""Finite compatibility of a candidate ensemble with a given feasible response law."""

from itertools import permutations, product
import numpy as np


def assign_column(values, bounds, fixed, strict=False):
    """Match one empirical marginal. None means no feasible assignment."""
    a = list(sorted(values))
    out = bounds.copy()
    for v in bounds[fixed]:
        if v not in a:
            return None
        a.remove(v)
    free = np.flatnonzero(~fixed)
    j = free[np.argsort(bounds[free])]
    out[j] = a
    ok = out[j] < bounds[j] if strict else out[j] <= bounds[j]
    return out if np.all(ok) else None


def solve(values, h, fixed, strict):
    result = []
    for col in range(h.shape[1]):
        z = assign_column(values[:, col], h[:, col], fixed[:, col], strict)
        if z is None:
            return None
        result.append(z)
    return np.column_stack(result)


def envelope(z):
    return np.maximum(z, z.max(-1, keepdims=True) - 1.0)


def check():
    rng = np.random.default_rng(413)
    counts = np.zeros(2, dtype=int)
    for k in range(500):
        x = rng.integers(0, 6, (3, 3)).astype(float)
        f = np.maximum(0.0, x.max(-1, keepdims=True) - 1.0)
        h = envelope(x)
        v = x.copy()
        if k % 4 == 0:
            v = h.copy()
        elif k % 4 == 1:
            v[rng.integers(3), rng.integers(3)] = rng.integers(6)
        elif k % 4 == 2:
            v = rng.integers(0, 6, (3, 3)).astype(float)
        v = rng.permuted(v, axis=0)
        all_cases = np.array(list(product(*[list(permutations(c)) for c in v.T]))).transpose(
            0, 2, 1
        )
        same = (envelope(all_cases) == h).all((1, 2))
        for strict in (False, True):
            fixed = (x == h) if strict else (h > f)
            feasible = same & (((all_cases == h) == fixed).all((1, 2)) if strict else True)
            solution = solve(v, h, fixed, strict)
            assert (solution is not None) == feasible.any()
            if solution is not None:
                counts[int(strict)] += 1
                assert ((all_cases[feasible] == solution).all((1, 2))).any()
    print("500 marginal tests per rule, 216 permutations each. Feasible cases", counts)


if __name__ == "__main__":
    check()
