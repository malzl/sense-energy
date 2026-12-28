"""Finite checks for the capacity identities. All enumerations use integer arithmetic."""

from collections import defaultdict
from itertools import combinations_with_replacement, product
from math import lcm

import numpy as np

T, C, B, Q_MAX = 4, 2, 4, 4  # One hour per reading.
SCALE = lcm(*range(1, T + 1))


def grid(upper):
    return np.array(list(product(range(upper + 1), repeat=T)), dtype=np.int64)


def direct_capacity(x):
    """Scan all candidate limits in units of 1/12, from high to low."""
    m = np.full(len(x), -1)
    for k in range(SCALE * x.max(), -1, -1):
        above = np.maximum(x * SCALE - k, 0)
        m[(above.max(1) <= SCALE * C) & (above.sum(1) <= SCALE * B)] = k
    assert (m >= 0).all()
    # The closed form uses only integer maxima and division by k <= T.
    # All candidates therefore lie on the grid used by the direct scan.
    prefix = np.sort(x, axis=1)[:, ::-1].cumsum(1)
    candidates = (prefix - B) * (SCALE // np.arange(1, T + 1))
    formula = np.maximum(0, np.maximum((x.max(1) - C) * SCALE, candidates.max(1)))
    np.testing.assert_array_equal(m, formula)
    return m


def check_gains(x, m, d, schedules):
    """Compare direct schedules to the representation, then recover d."""
    s = d.max(1)
    peak = SCALE * x.max(1)
    g = peak[:, None] - np.maximum(SCALE * (x[:, None] - schedules), 0).max(2)
    np.testing.assert_array_equal(
        g, s[:, None] - np.maximum(d[:, None] - SCALE * schedules, 0).max(2)
    )
    np.testing.assert_array_equal(np.maximum(SCALE * x - d, 0).max(1), m)
    for i in range(T):
        z = d.copy()
        z[:, i] = 0
        gain_i = peak - np.maximum(SCALE * x - z, 0).max(1)
        np.testing.assert_array_equal(d[:, i], s - gain_i)
    print(len(x), "trajectories and", len(schedules), "integer schedules verified")


def check_marginals(discharge):
    """Full column rank modulo a prime certifies full real column rank."""
    schedules = grid(2 * C)
    schedules = schedules[schedules.sum(1) <= 2 * B]
    # The candidate support consists of every integer d in U. Use x=d and m=0.
    gain = 2 * discharge.max(1)[:, None] - np.maximum(2 * discharge[:, None] - schedules, 0).max(2)
    events = gain[:, :, None] >= np.arange(2 * C + 1)
    matrix = events.reshape(len(discharge), -1).T.astype(np.int64)
    prime = 101
    for j in range(len(discharge)):
        pivots = np.flatnonzero(matrix[j:, j])
        assert len(pivots)
        row = j + pivots[0]
        matrix[[j, row]] = matrix[[row, j]]
        matrix[j] = matrix[j] * pow(int(matrix[j, j]), -1, prime) % prime
        matrix[j + 1 :] = (matrix[j + 1 :] - matrix[j + 1 :, j, None] * matrix[j]) % prime
    print(len(discharge), "independent columns for the map to marginal gain laws")


def check_capacity_sets(d, a, m, eligible):
    """At q <= Q_MAX every feasible reading is <= Q_MAX + C."""
    group = defaultdict(set)
    for di, ai, mi in zip(d[eligible] // SCALE, a[eligible], m[eligible] // SCALE, strict=True):
        group[(tuple(di), ai)].add(mi)
    for (di, ai), qs in group.items():
        if max(di) < C and sum(di) < B:
            assert qs == {0}
            continue
        change = max(abs(di[i] - di[i + 1]) for i in range(T - 1))
        assert ai >= change
        low = 0
        if ai > change:
            rho = max(di[j] for i in range(T) if di[i] == 0 for j in range(T) if abs(i - j) == 1)
            low = ai - rho
        assert qs == set(range(low, Q_MAX + 1))
    print(len(group), "distinct pairs of discharge vector and largest change verified")


def check_local(x, d, a, m, eligible):
    """Enumerate all fixed extremal pairs and candidate limits including ties."""
    n = 0
    distance = np.abs(np.arange(T)[:, None] - np.arange(T))
    for i in np.flatnonzero(eligible & (m > 0)):
        z, mm = x[i], m[i] // SCALE
        same_pair = (a == a[i]) & np.all(d == d[i], axis=1)
        for peak in np.flatnonzero(np.abs(np.diff(z)) == a[i]):
            fixed = z >= mm
            fixed[peak : peak + 2] = True
            costs = distance * a[i]
            for q in range(Q_MAX + 1):
                n += 1
                base = z + q - mm
                targets = (m == q * SCALE) & same_pair & np.all(x[:, fixed] == base[fixed], axis=1)
                assert bool(targets.any()) == (q >= mm - z[fixed].min())
                if not targets.any():
                    continue
                lo = np.maximum(0, (base[fixed] - costs[:, fixed]).max(1))
                hi = (np.where(fixed, base, q) + costs).min(1)
                y = np.minimum(hi, np.maximum(z, lo))
                assert np.any(np.all(y == x[targets], axis=1))
                np.testing.assert_array_equal(abs(y - z), np.abs(x[targets] - z).min(0))
    print(n, "fixed pair, trajectory and limit combinations verified")


def check_projection():
    """Exhaustive CRPS projection for equally weighted laws of three atoms."""
    levels = np.arange(Q_MAX + 1)
    atoms = np.array(list(combinations_with_replacement(levels, 3)))
    counts = (atoms[:, :, None] <= levels).sum(1)
    # The integral between two integer CDFs is a sum on intervals of length one.
    distances = ((counts[:, None] - counts) ** 2).sum(2)
    n = 0
    for forced in range(4):
        for lower in counts:
            if lower[0] < forced:
                continue
            compatible = ((counts <= lower) & (counts >= forced)).all(1)
            loss = distances[:, compatible]
            assert ((loss == loss.min(1, keepdims=True)).sum(1) == 1).all()
            optimum = counts[compatible][loss.argmin(1)]
            expected = np.maximum(forced, np.minimum(counts, lower))
            np.testing.assert_array_equal(optimum, expected)
            n += len(counts)
    print(n, "empirical capacity projections verified")


def main():
    if not __debug__:
        raise RuntimeError("Enable assertions for the finite checks")
    x = grid(Q_MAX + C)
    m = direct_capacity(x)
    d = np.maximum(x * SCALE - m[:, None], 0)
    a = np.abs(np.diff(x, axis=1)).max(1)
    schedules = grid(C)
    schedules = schedules[schedules.sum(1) <= B]
    check_gains(x, m, d, schedules)
    check_marginals(schedules)
    eligible = (m % SCALE == 0) & (m <= Q_MAX * SCALE)
    check_capacity_sets(d, a, m, eligible)
    check_local(x, d, a, m, eligible)
    check_projection()


if __name__ == "__main__":
    main()
