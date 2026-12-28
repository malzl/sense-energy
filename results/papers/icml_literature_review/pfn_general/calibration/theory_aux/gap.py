"""An integer instance with a strict per-trajectory relaxation gap."""

from fractions import Fraction
from itertools import permutations

import numpy as np
from scipy.optimize import linprog

a, b, c = np.array([[7, 9, 4, 8, 1, 3], [5, 8, 3, 7, 1, 6], [2, 5, 7, 3, 1, 4]])
n = len(a)
target = 14
rows = np.array(
    [
        [0, 0, 0],
        [0, 5, 4],
        [1, 2, 0],
        [1, 4, 5],
        [2, 2, 2],
        [2, 3, 3],
        [3, 4, 1],
        [3, 0, 4],
        [4, 1, 1],
        [4, 5, 2],
        [5, 3, 5],
        [5, 1, 3],
    ]
)


def check():
    assert (a + b + c).sum() == n * target
    for axis in rows.T:
        assert np.all(np.bincount(axis) == 2)
    assert np.all(a[rows[:, 0]] + b[rows[:, 1]] + c[rows[:, 2]] == target)
    p = np.asarray(list(permutations(range(n))))
    # For each b permutation, reverse order is optimal for assigning c.
    loss = ((np.sort(a + b[p], axis=1) + np.sort(c)[::-1] - target) ** 2).sum(1)
    assert loss.min() == 2
    ai, bj, ck = a[:, None, None], b[None, :, None], c[None, None, :]
    rows3 = np.indices((n, n, n)).reshape(3, -1).T
    A = np.hstack([np.eye(n)[ii] for ii in rows3.T]).T
    for value in [Fraction(1, 4), Fraction(1), Fraction(4), Fraction(16)]:
        u = value / (1 + 2 * value)
        val = (bj + u * ai) ** 2 + (ck + u * ai) ** 2 + value * (bj + ck + 2 * u * ai) ** 2
        expansion = value * (ai + bj + ck) ** 2 + bj**2 + ck**2 - u * ai**2
        assert np.all(val == expansion)
        lb = n * target**2 * value + int((b * b + c * c).sum()) - u * int((a * a).sum())
        lp = linprog(
            val.ravel().astype(float), A_eq=A, b_eq=np.ones(3 * n), bounds=(0, None), method="highs"
        )
        assert lp.success
        np.testing.assert_allclose(float(lb), lp.fun, atol=1.0e-9)
        integer = lb + value * int(loss.min())
        print(float(value), "LP", lb, "integer", integer, "difference", integer - lb)


if __name__ == "__main__":
    check()
