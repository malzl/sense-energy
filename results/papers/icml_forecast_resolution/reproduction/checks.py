"""Run with 'python checks.py'. Requires only NumPy and interval_assignment.py."""

import numpy as np
from interval_assignment import from_grid, interval_assignment


def feasible(lower, upper, radius):
    """Propagate the set of attainable corrections, independently of the solver."""
    left, right = lower[0], upper[0]
    for lo, hi in zip(lower[1:], upper[1:]):
        left = max(left - radius, lo)
        right = min(right + radius, hi)
        if left > right:
            return False
    return True


def check_path(lower, upper, correction, radius):
    """Verify feasibility, minimal distortion and the choice closest to zero."""
    tol = 1e-10
    assert np.all(correction >= lower - tol)
    assert np.all(correction <= upper + tol)
    np.testing.assert_allclose(np.max(np.abs(np.diff(correction))), radius, atol=tol)
    assert feasible(lower, upper, radius + tol)
    if radius > tol:
        assert not feasible(lower, upper, radius - tol)

    # Direct evaluation over all pairs, independently of the two linear sweeps.
    t = np.arange(len(correction))
    distance = np.abs(t[:, None] - t[None, :])
    lo = np.max(lower - radius * distance, axis=1)
    hi = np.min(upper + radius * distance, axis=1)
    np.testing.assert_allclose(correction, np.clip(0, lo, hi), atol=tol)


def largest_change(paths):
    return np.max(np.abs(np.diff(paths, axis=-1)), axis=-1)


def check_score_bound(x, y, radius):
    """Integrate the squared CDF difference exactly between consecutive knots."""
    before, after = largest_change(x), largest_change(y)
    assert np.all(np.abs(after - before) <= radius + 1e-10)
    points = np.sort(np.r_[before, after])
    original = np.mean(before[:, None] <= points[None, :-1], axis=0)
    revised = np.mean(after[:, None] <= points[None, :-1], axis=0)
    distance = np.sum((original - revised) ** 2 * np.diff(points))
    assert distance <= radius.mean() + 1e-10


def check_forecast(x, q, levels):
    m, times = x.shape
    y, details = interval_assignment(x, q, levels, return_details=True)

    # Construct the midpoint and boundary grids separately with numpy.interp.
    grid = np.stack([np.interp(np.arange(2 * m + 1) / (2 * m), levels, row) for row in q], axis=1)
    mid, edges = grid[1::2], grid[::2]
    labels = details["labels"]
    np.testing.assert_array_equal(
        np.sort(labels, axis=0), np.tile(np.arange(m)[:, None], (1, times))
    )
    lower = np.take_along_axis(edges[:-1], labels, axis=0)
    upper = np.take_along_axis(edges[1:], labels, axis=0)
    columns = details["column_solution"]
    assert np.all(columns >= lower - 1e-10)
    assert np.all(columns <= upper + 1e-10)

    def cost(z):
        c = z - x
        return np.sum(c**2) + 4 * np.sum(np.diff(c, axis=1) ** 2)

    initial = np.empty_like(x)
    for t in range(times):
        initial[np.argsort(x[:, t], kind="stable"), t] = mid[:, t]
    assert cost(columns) <= cost(initial) + 1e-9

    radius = details["max_distortion"]
    for i in range(m):
        check_path(lower[i] - x[i], upper[i] - x[i], y[i] - x[i], radius[i])
    check_score_bound(x, y, radius)


def check_examples():
    # A single path must traverse a correction of at least two in two steps.
    x = np.zeros((1, 3))
    midpoints = np.array([[0.5, 2.0, 3.5]])
    edges = np.array([[0.0, 0.0, 3.0], [1.0, 4.0, 4.0]])
    y, info = from_grid(x, midpoints, edges, return_details=True)
    np.testing.assert_array_equal(y, [[1.0, 2.0, 3.0]])
    np.testing.assert_array_equal(info["max_distortion"], [1.0])

    # The reflected process can occupy every bin with the exact maximum rate.
    for m in (3, 8, 16):
        for n in (2, 24, 96):
            phase = (2 * np.arange(m)[:, None] + 0.5) / m
            paths = 1 - np.abs((phase + np.arange(n + 1) / n) % 2 - 1)
            ranks = np.sort(paths, axis=0)
            lower = np.arange(m)[:, None] / m
            assert np.all(ranks >= lower - 1e-12)
            assert np.all(ranks <= lower + 1 / m + 1e-12)
            np.testing.assert_allclose(n * largest_change(paths), 1.0)

    # This dyadic grid lets us compare the two interfaces without interpolation noise.
    x = np.array([[0.0, 1.0], [0.0, -1.0]])
    grid = np.tile(np.arange(5)[:, None], (1, 2))
    np.testing.assert_array_equal(
        interval_assignment(x, grid.T, np.arange(5) / 4),
        from_grid(x, grid[1::2], grid[::2]),
    )


def main():
    check_examples()
    rng = np.random.default_rng(413)
    levels = np.array([0.01, 0.05, 0.25, 0.5, 0.75, 0.95, 0.99])
    forecasts = paths = 0
    for m in (1, 2, 5, 16, 32):
        for times in (2, 3, 12, 48):
            x = rng.normal(size=(4, m, times))
            q = np.sort(rng.normal(size=(4, times, len(levels))), axis=-1)
            x[1] = np.round(x[1])
            q[1] = np.round(q[1])
            q[2] = 0
            x[3] = 0
            batch = interval_assignment(x, q, levels)
            for original, marginal, revised in zip(x, q, batch):
                np.testing.assert_array_equal(
                    revised, interval_assignment(original, marginal, levels)
                )
                check_forecast(original, marginal, levels)
                forecasts += 1
                paths += m
    print(f"All checks passed for {forecasts} synthetic forecasts and {paths} paths.")


if __name__ == "__main__":
    main()
