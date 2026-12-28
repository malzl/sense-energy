"""Interval assignment for an ensemble of forecast paths.

Only NumPy is required. The procedure uses no realised outcomes. Times must be
equally spaced. The input paths and the marginal forecast must use the same units.

Example
-------
>>> import numpy as np
>>> x = np.array([[0., 1., 2.], [2., 1., 0.]])
>>> q = np.tile([0., 1., 2.], (3, 1))
>>> revised = interval_assignment(x, q, [0., 0.5, 1.])
>>> revised.shape
(2, 3)
"""

import numpy as np


def _finite(values, name):
    array = np.asarray(values, dtype=np.float64)
    if not np.all(np.isfinite(array)):
        raise ValueError(f"{name} must be finite")
    return array


def _paths(values):
    paths = _finite(values, "paths")
    if paths.ndim < 2 or paths.shape[-2] < 1 or paths.shape[-1] < 2:
        raise ValueError("Provide at least one path and two equally spaced times")
    return paths


def _interpolate(q, levels, probabilities):
    """Piecewise linear quantiles with constant tails, returned in rank order."""
    left = np.searchsorted(levels, probabilities) - 1
    left = np.clip(left, 0, levels.size - 2)
    fraction = (probabilities - levels[left]) / (levels[left + 1] - levels[left])
    values = q[..., left] + (q[..., left + 1] - q[..., left]) * np.clip(fraction, 0, 1)
    return values.swapaxes(-1, -2)


def _ranks(values):
    """Return a zero-based rank for every member, with ties in input order."""
    order = np.argsort(values, axis=-2, kind="stable")
    return np.argsort(order, axis=-2)


def _assign(values, ranks):
    return np.take_along_axis(values, ranks, axis=-2)


def _column_updates(x, midpoints, lower, upper):
    """Alternate exact minimisation over all even and all odd time columns."""
    y = _assign(midpoints, _ranks(x))
    penalty = 4.0
    neighbours = np.full(x.shape[-1], 2)
    neighbours[[0, -1]] = 1

    for _ in range(6):
        for parity in (0, 1):
            # The end times have only one neighbour. Missing terms are zero.
            correction = y - x
            total = np.zeros_like(correction)
            total[..., :-1] = correction[..., 1:]
            total[..., 1:] += correction[..., :-1]
            centre = x + penalty * total / (1 + penalty * neighbours)
            times = slice(parity, None, 2)
            target = centre[..., times]
            labels = _ranks(target)
            y[..., times] = np.clip(
                target,
                _assign(lower[..., times], labels),
                _assign(upper[..., times], labels),
            )
    return y


def _minimax(lower, upper):
    """Project zero onto the tightest feasible envelopes of the correction."""
    times = lower.shape[-1]
    radius = np.zeros(lower.shape[:-1])

    # The correction can change by at most r per step only if every pair of
    # allowed intervals is separated by at most r times its temporal distance.
    for t in range(1, times):
        for s in range(t):
            gap = np.maximum(lower[..., t] - upper[..., s], lower[..., s] - upper[..., t])
            lag = t - s
            np.divide(gap, lag, out=radius, where=gap > radius * lag)

    # Propagate each constraint in both directions. The two sweeps compute
    # max_s(lower_s - r |s-t|) and min_s(upper_s + r |s-t|) at every t.
    a, b = lower.copy(), upper.copy()
    for t in range(1, times):
        a[..., t] = np.maximum(a[..., t], a[..., t - 1] - radius)
        b[..., t] = np.minimum(b[..., t], b[..., t - 1] + radius)
    for t in range(times - 2, -1, -1):
        a[..., t] = np.maximum(a[..., t], a[..., t + 1] - radius)
        b[..., t] = np.minimum(b[..., t], b[..., t + 1] + radius)

    return np.clip(np.zeros_like(a), a, b), radius


def _solve(x, midpoints, edges, return_details):
    lower, upper = edges[..., :-1, :], edges[..., 1:, :]
    columns = _column_updates(x, midpoints, lower, upper)
    # Adjacent intervals share a boundary. Recompute stable ranks to resolve
    # ties before fixing a single assignment for the minimax step.
    labels = _ranks(columns)
    correction, radius = _minimax(_assign(lower, labels) - x, _assign(upper, labels) - x)
    revised = x + correction
    if return_details:
        return revised, {
            "column_solution": columns,
            "labels": labels,
            "max_distortion": radius,
        }
    return revised


def interval_assignment(paths, quantiles, levels, *, return_details=False):
    """Revise paths using quantiles supplied separately at each forecast time.

    Parameters
    ----------
    paths : array of shape (..., m, T)
        Original m paths at T times. Leading axes index independent forecasts.
    quantiles : array of shape (..., T, K)
        Nondecreasing quantile values at each time, with the same leading axes.
    levels : array of shape (K,)
        At least two strictly increasing probabilities in [0, 1]. Between
        these levels the quantiles are linear. Beyond them they are constant.
    return_details : bool
        If true, also return a dictionary with the solution after six sweeps,
        final interval labels and the smallest maximum increment distortion
        attainable per path given those labels.

    Returns
    -------
    revised : ndarray of shape (..., m, T)
        One value per closed probability interval at each time, in original
        path order. If requested, the return value is (revised, details).
    """
    x = _paths(paths)
    q = _finite(quantiles, "quantiles")
    p = _finite(levels, "levels")
    if p.ndim != 1 or p.size < 2 or p[0] < 0 or p[-1] > 1 or np.any(np.diff(p) <= 0):
        raise ValueError("levels must be strictly increasing probabilities in [0, 1]")
    if q.shape != x.shape[:-2] + (x.shape[-1], p.size):
        raise ValueError("quantiles must match the batch axes, times and probability levels")
    if np.any(np.diff(q, axis=-1) < 0):
        raise ValueError("quantiles must be nondecreasing along the final axis")

    m = x.shape[-2]
    midpoints = _interpolate(q, p, (np.arange(m) + 0.5) / m)
    edges = _interpolate(q, p, np.arange(m + 1) / m)
    return _solve(x, midpoints, edges, return_details)


def from_grid(paths, midpoints, edges, *, return_details=False):
    """Use quantiles already evaluated at all midpoint and boundary levels.

    For m paths, midpoints[..., k, :] gives the quantile of order (k+0.5)/m
    and edges[..., k, :] the quantile of order k/m. Shapes are (..., m, T)
    and (..., m+1, T) respectively. This interface also accepts grids derived
    directly from an empirical distribution. Output matches interval_assignment.
    """
    x = _paths(paths)
    mid = _finite(midpoints, "midpoints")
    bounds = _finite(edges, "edges")
    if mid.shape != x.shape or bounds.shape != x.shape[:-2] + (x.shape[-2] + 1, x.shape[-1]):
        raise ValueError("Provide one midpoint per path and one additional boundary per time")
    if np.any(mid < bounds[..., :-1, :]) or np.any(mid > bounds[..., 1:, :]):
        raise ValueError("Each midpoint must lie between its two adjacent boundaries")
    return _solve(x, mid, bounds, return_details)
