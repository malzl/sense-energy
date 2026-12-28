"""Exact empirical variogram score for time pairs and a convex forecast mixture."""

from joint_pool import np, numba


@numba.njit
def residuals(rows, obs):
    """Absolute differences (p=1) for every unordered pair of times i < j."""
    n, k, m, t = rows.shape
    d = t * (t - 1) // 2
    z = np.zeros((n, k, d))
    for a in range(n):
        for b in range(k):
            for r in range(m):
                offset = 0
                for i in range(t - 1):
                    xi = rows[a, b, r, i]
                    for j in range(i + 1, t):
                        z[a, b, offset + j - i - 1] += abs(xi - rows[a, b, r, j])
                    offset += t - 1 - i
            offset = 0
            for i in range(t - 1):
                for j in range(i + 1, t):
                    p = offset + j - i - 1
                    z[a, b, p] = z[a, b, p] / m - abs(obs[a, i] - obs[a, j])
                offset += t - 1 - i
    return z


def variogram(rows, obs):
    """For unit-sum weights w, the time-pair score equals w.T @ Gram @ w."""
    z = residuals(np.ascontiguousarray(rows), np.ascontiguousarray(obs))
    gram = (z @ z.transpose(0, 2, 1)) / z.shape[-1]
    # Compare an unequal mixture against the direct definition using both
    # directions and excluding only diagonal terms.
    _, k, m, t = rows.shape
    w = np.arange(1, k + 1, dtype=float)
    w /= w.sum()
    y = obs[0]
    f = rows[0]
    deltas = np.abs(f[:, :, :, None] - f[:, :, None, :]).mean(axis=1)
    direct = (np.einsum("k,kij->ij", w, deltas) - np.abs(y[:, None] - y[None, :])) ** 2
    np.testing.assert_allclose(
        w @ gram[0] @ w, direct.sum() / (t * (t - 1)), atol=1.0e-10, rtol=1.0e-12
    )
    return gram
