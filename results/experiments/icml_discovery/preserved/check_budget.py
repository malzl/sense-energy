"""Finite energy budget theorem checked independently using every vector on a small grid."""

import numpy as np
from itertools import product
from budgeted import floor


def check():
    grid = np.array(list(product(np.arange(4), repeat=3)), dtype=float)
    for c in (0.0, 1.0, 2.0, 3.0):
        for b in (0.0, 1.0, 2.0, 3.0, 5.0):
            U = grid[(grid.sum(1) <= b) & (grid.max(1) <= c)]
            res = np.maximum(0.0, (grid[:, None, :] - U[None, :, :]).max(2))
            best = res.min(1)
            analytic = floor(grid, b, c)
            # On discrete grids a continuous optimum can be between levels.
            np.testing.assert_array_equal(np.ceil(analytic), best)
            clipped = np.maximum(grid, best[:, None])
            reconstructed = np.column_stack([res[:, U[:, i] == 0].min(1) for i in range(3)])
            np.testing.assert_array_equal(reconstructed, clipped)
            for v in grid:
                t = v.min()
                keep = (U <= v - t).all(1)
                np.testing.assert_array_equal((clipped <= v).all(1), (res[:, keep] <= t).any(1))
                for j, u in enumerate(U):
                    np.testing.assert_array_equal(
                        np.all(clipped <= v.min() + u, axis=1), res[:, j] <= v.min()
                    )
            for i, z in enumerate(clipped):
                np.testing.assert_array_equal(abs(clipped - z).max(1), abs(res - res[i]).max(1))
    print(
        "20 discharge sets, 64 input profiles and 64 thresholds each. All event and distance identities passed."
    )


if __name__ == "__main__":
    check()
