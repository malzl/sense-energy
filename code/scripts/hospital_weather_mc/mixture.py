"""Exact empirical quantiles of sums of independent, equally weighted samples."""

import numpy as np
from numba import njit


@njit(cache=True)
def _select(x, noise, k, frac, lo, hi, cut):
    """Find ranks k and k+1 in the merger of the sorted runs x + noise[j]."""
    m, r = len(x), len(noise)
    lo[:] = 0
    hi[:] = m
    pivot_row = k // m
    while True:
        # A pivot in the longest remaining run removes at least half that run.
        pivot = x[(lo[pivot_row] + hi[pivot_row]) // 2] + noise[pivot_row]
        below, through = 0, 0
        longest_left, longest_right = 0, 0
        left_row, right_row = 0, 0
        successor = np.inf
        for j in range(r):
            a, b = lo[j], hi[j]
            z = noise[j]
            # Compare actual floating-point sums, including ties due to rounding.
            while a < b:
                mid = (a + b) // 2
                if x[mid] + z < pivot:
                    a = mid + 1
                else:
                    b = mid
            below += a
            cut[0, j] = a
            if a - lo[j] > longest_left:
                longest_left = a - lo[j]
                left_row = j
            if a < hi[j] and x[a] + z == pivot:
                a += 1
                b = hi[j]
                if a < b and x[a] + z == pivot:
                    while a < b:
                        mid = (a + b) // 2
                        if x[mid] + z <= pivot:
                            a = mid + 1
                        else:
                            b = mid
            through += a
            cut[1, j] = a
            if hi[j] - a > longest_right:
                longest_right = hi[j] - a
                right_row = j
            # A previously discarded value can still be the successor.
            if a < m:
                successor = min(successor, x[a] + z)
        if k < below:
            hi[:] = cut[0]
            pivot_row = left_row
        elif k >= through:
            lo[:] = cut[1]
            pivot_row = right_row
        else:
            if frac == 0.0 or k + 1 < through:
                return pivot
            # Same interpolation convention as numpy.quantile(method="linear").
            delta = successor - pivot
            if frac < 0.5:
                return pivot + delta * frac
            return successor - delta * (1.0 - frac)


@njit(cache=True)
def _mixture(sorted_shift, noise, levels):
    n, m = sorted_shift.shape
    r = len(noise)
    lo = np.empty(r, dtype=np.int64)
    hi = np.empty_like(lo)
    cut = np.empty((2, r), dtype=np.int64)
    out = np.empty((n, len(levels)), dtype=np.float64)
    ranks = levels * (m * r - 1)
    for i in range(n):
        x = sorted_shift[i]
        if np.isnan(x[-1]):
            out[i, :] = np.nan
            continue
        for j, rank in enumerate(ranks):
            k = int(rank)
            out[i, j] = _select(x, noise, k, rank - k, lo, hi, cut)
    return out


def mixture_q(shift, noise, levels):
    """Per-row linear quantiles of every shift + noise pair, without forming pairs.

    shift has shape (cases, members). Noise and levels are shared 1-D arrays.
    Returns shape (cases, levels). Inputs are left unchanged.
    """
    shift = np.asarray(shift, dtype=np.float64)
    noise = np.asarray(noise, dtype=np.float64)
    levels = np.asarray(levels, dtype=np.float64)
    if shift.ndim != 2 or noise.ndim != 1 or levels.ndim != 1:
        raise ValueError("Expected 2-D shift and 1-D noise and levels")
    if shift.shape[1] == 0 or noise.size == 0:
        raise ValueError("Both samples must be nonempty")
    if not np.all((levels >= 0) & (levels <= 1)):
        raise ValueError("Quantile levels must be in [0, 1]")
    if np.isnan(noise).any():
        return np.full((len(shift), len(levels)), np.nan)
    if np.isinf(noise).any() or np.isinf(shift).any():
        raise ValueError("Infinite samples are unsupported")
    return _mixture(np.sort(shift, axis=1), np.sort(noise), np.ascontiguousarray(levels))
