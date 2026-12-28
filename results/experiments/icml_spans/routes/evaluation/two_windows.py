"""Enumerate the two-block identity and finite-family dimension construction."""

from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd


def test(t):
    # All first and last endpoints, including two singleton windows.
    sets = list(range(1, 2**t))

    def inside(i, j):
        return ((1 << (j - i + 1)) - 1) << i

    def endpoints(s):
        return [i for i in range(t) if (s >> i) & 1]

    def runs(s):
        return (s & ~(s << 1)).bit_count()

    blocks = sorted((s for s in sets[:-1] if runs(s) <= 2), key=int.bit_count)
    A = np.array(blocks, dtype=int)
    Z = ((A[:, None] & A[None, :]) == A[None, :]).astype(int)
    np.testing.assert_array_equal(np.tril(Z), Z)
    assert np.all(np.diag(Z) == 1)
    levels = np.array([0.03, 0.095, 0.2])
    profiles = np.array(
        [[0.2 if s >> i & 1 else 0.2 - level for i in range(t)] for s in blocks for level in levels]
    )
    profiles = np.vstack([profiles, np.full(t, 0.2)])
    # Direct peak calculation after a single common decrement in the selected slots.
    M = np.array(
        [
            (
                profiles.max(1)
                - np.maximum(0, (profiles - d * np.array([(s >> i) & 1 for i in range(t)])).max(1))
            )
            for s in blocks
            for d in levels
        ]
    )
    expected = np.kron(Z, np.minimum.outer(levels, levels))
    np.testing.assert_allclose(M[:, :-1], expected, atol=1e-14)
    np.testing.assert_allclose(M[:, -1], 0)
    count = 0
    for s in sets:
        hits = endpoints(s)
        a, b = hits[0], hits[-1]
        for i, j, k, end in combinations(range(t + 1), 4):
            # All disjoint nonadjacent pairs via half-open endpoints.
            left = inside(i, j - 1)
            right = inside(k, end - 1)
            only_left = a >= i and b < j
            only_right = a >= k and b < end
            cross = (a >= i and b < end) and any(
                x < j and y >= k for x, y in zip(hits[:-1], hits[1:], strict=True)
            )
            assert sum([only_left, only_right, cross]) == ((s & (left | right)) == s)
            count += 1
    assert count == (2**t - 1) * len([s for s in blocks if runs(s) == 2])
    return dict(
        periods=t,
        action_sets=len(blocks),
        values=3 * len(blocks),
        containment_checks=count,
        direct_value_checks=M.size,
    )


if __name__ == "__main__":
    df = pd.DataFrame([test(t) for t in range(3, 10)])
    print(df.to_string(index=False))
    df.to_csv(Path(__file__).parent / "tables/two_windows.csv", index=False)
