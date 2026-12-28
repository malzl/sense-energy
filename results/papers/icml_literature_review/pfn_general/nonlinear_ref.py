"""Conditioning baselines for a system of overlapping sums and maxima.

Biswas et al. (2026), Nonlinear Probabilistic Forecast Reconciliation,
https://arxiv.org/html/2604.26668v3, section 3.2 and Algorithm 1.
The companion note describes implementation choices and a separate paired update.
All arrays are in the same original measurement units, including sums.
"""

import numpy as np
from scipy.special import ndtri


def _inputs(draws, M, present):
    y = np.asarray(draws, dtype=np.float64)
    M = np.asarray(M, dtype=np.float64)
    if M.ndim != 2 or (M.shape[1] == 0) or not np.isin(M, [0, 1]).all() or (M.sum(1) == 0).any():
        raise ValueError("M must be a binary matrix with no empty rows")
    r, m = M.shape
    p = m + 2 * r
    if y.ndim != 3 or y.shape[1] < 2 or y.shape[-1] != p:
        raise ValueError("Expected (cases, draws, m+2r) with at least two draws per case")
    keep = np.ones(p, dtype=bool) if present is None else np.asarray(present, dtype=bool)
    if keep.shape != (p,) or not keep[:m].all():
        raise ValueError("present must be a common mask retaining all bottom series")
    x = y[:, :, :m]
    u = y[:, :, m:][:, :, keep[m:]]
    if not np.isfinite(x).all() or not np.isfinite(u).all():
        raise ValueError("All retained draws must be finite")
    sums = M[keep[m : m + r]]
    groups = [np.flatnonzero(row) for row in M[keep[m + r :]]]
    return x, u, sums, groups


def _aggregate(x, sums, groups):
    k = len(sums)
    result = np.empty((*x.shape[:-1], k + len(groups)))
    if k:
        result[:, :, :k] = x @ sums.T
    for j, idx in enumerate(groups, k):
        result[:, :, j] = x[:, :, idx].max(axis=2)
    return result


def _transpose(x):
    return x.swapaxes(-1, -2)


def _center(a):
    # Subtract a representative value first to preserve exact zeros in
    # constant ensemble columns, including noninteger values.
    b = a - a[:, :1]
    return b - b.mean(1, keepdims=True)


def _shrink(values):
    """Schafer-Strimmer estimate with a diagonal target and empirical divisor n."""
    n = values.shape[1]
    z = _center(values)
    cov = _transpose(z) @ z / n
    sd = np.sqrt(cov.diagonal(axis1=1, axis2=2))[:, None, :]
    u = np.divide(z, sd, out=np.zeros_like(z), where=sd > 0)
    corr2 = (_transpose(u) @ u / n) ** 2
    u2 = u * u
    var = (_transpose(u2) @ u2 / n - corr2) / (n - 1)
    diag = np.arange(corr2.shape[-1])
    corr2[:, diag, diag] = 0.0
    var[:, diag, diag] = 0.0
    d = corr2.sum((1, 2))
    rate = np.divide(var.sum((1, 2)), d, out=np.ones_like(d), where=d > 0).clip(0, 1)
    shrink = (1 - rate[:, None, None]) * cov
    shrink[:, diag, diag] = cov[:, diag, diag]
    return shrink, rate


def _stable(a):
    # A common scale within each case preserves equivariance to a change of units.
    scale = np.maximum(0.0, a.diagonal(axis1=1, axis2=2).max(1))
    jitter = np.where(scale > 0, scale, 1.0) * 1.0e-10
    return (a + _transpose(a)) * 0.5 + jitter[:, None, None] * np.eye(a.shape[1])


def _chol(a):
    L = np.linalg.cholesky(_stable(a))
    return L * (a.diagonal(axis1=1, axis2=2) > 0)[:, :, None]


def _posterior(x, u, sums, groups):
    """Unscented update under independent Gaussian bottom and upper forecasts."""
    m = x.shape[2]
    base = x.mean(axis=1)
    obs = u.mean(axis=1)
    P, _ = _shrink(x)
    R, _ = _shrink(u)
    # lambda=1, beta=2 and alpha=.001. Use radius sqrt(m+lambda)
    # so the sigma-point covariance is P for every bottom dimension.
    offset = _transpose(_chol(P)) * np.sqrt(m + 1.0)
    shift = np.concatenate([np.zeros_like(x[:, :1]), offset, -offset], axis=1)
    wm = np.full(2 * m + 1, 0.5 / (m + 1.0))
    wm[0] *= 2.0
    wc = wm.copy()
    wc[0] += 1.0 - 0.001**2 + 2.0
    mapped = _aggregate(base[:, None, :] + shift, sums, groups)
    predicted = wm @ mapped
    center = mapped - predicted[:, None, :]
    weighted = wc[None, :, None] * center
    V = _stable(_transpose(center) @ weighted + R)
    C = _transpose(shift) @ weighted
    gain_T = np.linalg.solve(V, _transpose(C))
    mean = base + ((obs - predicted)[:, None, :] @ gain_T)[:, 0]
    # The factor jitter can be amplified when constraints are nearly noiseless.
    # Work with the square-root factors to keep covariance positive semidefinite.
    innovation = shift - center @ gain_T
    cov = (
        _transpose(innovation) @ (wc[None, :, None] * innovation) + _transpose(gain_T) @ R @ gain_T
    )
    return mean, cov


def reconcile(draws, M, present=None, *, sampling="stratified", seed=715):
    """Approximate UKF conditioning. Return a bottom ensemble of the original size.

    draws[b,n,:] concatenates bottom levels, sums, then maxima.
    M has one binary row per group. present marks available columns.
    Select sampling='iid' for ordinary Gaussian Monte Carlo.
    """
    x, u, sums, groups = _inputs(draws, M, present)
    if u.shape[2] == 0:
        return x.copy()
    mean, cov = _posterior(x, u, sums, groups)
    rng = np.random.default_rng(seed)
    z = rng.standard_normal(x.shape)
    if sampling == "stratified":
        n = x.shape[1]
        q = ndtri((np.arange(n) + 0.5) / n)
        z = q[z.argsort(axis=1)]
    elif sampling != "iid":
        raise ValueError("sampling must be 'stratified' or 'iid'")
    return mean[:, None, :] + z @ _transpose(_chol(cov))


def paired(draws, M, present=None):
    """Paired empirical update with shrinkage of cross-block correlations.

    The update uses information about dependence across upper and bottom
    forecasts in paired draws. This is separate from the published UKF.
    """
    x, u, sums, groups = _inputs(draws, M, present)
    if u.shape[2] == 0:
        return x.copy()
    n = x.shape[1]
    f = _aggregate(x, sums, groups)
    e = f - u
    fc = _center(f)
    ec = _center(e)
    xc = _center(x)
    _, rate = _shrink(np.concatenate([x, u], axis=2))
    # Mix the joint empirical covariance of (x,f,u) with a block-diagonal
    # target retaining (x,f) intact and using independent upper forecasts.
    k = 1.0 - rate[:, None, None]
    g = k * ec + rate[:, None, None] * fc
    C = _transpose(xc) @ g / n
    V = (k * (_transpose(ec) @ ec) + rate[:, None, None] * (_transpose(fc) @ fc)) / n
    j = np.arange(u.shape[2])
    V[:, j, j] += rate[:, None] * np.mean(_center(u) ** 2, axis=1)
    correction = e @ np.linalg.solve(_stable(V), _transpose(C))
    return x - correction


def project(draws, M, present=None, *, steps=8):
    """Approximate nearest coherent points in the diagonal weighted metric (§3.1).

    Start at the better of the raw bottom vector and the WLS solution for sums.
    Local steps minimise a diagonal quadratic bound within each active region.
    Reject steps that increase the actual loss when the maximising period changes.
    This search is not guaranteed to find a global minimum.
    """
    x, u, sums, groups = _inputs(draws, M, present)
    if not u.shape[2]:
        return x.copy()
    k = len(sums)
    width = np.r_[np.ones(x.shape[2]), sums.sum(1), np.ones(len(groups))]
    var = np.concatenate([(_center(x) ** 2).mean(1), (_center(u) ** 2).mean(1)], axis=1)
    typical = (var / width).mean(1, keepdims=True)
    var += 0.001 * np.where(typical > 0, typical, 1.0) * width
    vb = var[:, : x.shape[2]]
    vu = var[:, x.shape[2] :]
    wb = 1 / vb[:, None, :]
    wu = 1 / vu[:, None, :]
    if k:
        R = (sums * vb[:, None, :]) @ sums.T
        idx = np.arange(k)
        R[:, idx, idx] += vu[:, :k]
        dx = _transpose(np.linalg.solve(R, _transpose(u[:, :, :k] - x @ sums.T))) @ sums
        z = x + dx * vb[:, None, :]
        if not groups:
            return z
    else:
        z = x.copy()
    curvature = wb + (wu[:, :, :k] * sums.sum(1)) @ sums

    def objective(y):
        diff = _aggregate(y, sums, groups) - u
        return ((y - x) ** 2 * wb).sum(2) + (diff**2 * wu).sum(2)

    raw = objective(x)
    loss = objective(z)
    z = np.where((loss < raw)[:, :, None], z, x)
    loss = np.minimum(loss, raw)
    rate = np.ones_like(loss)
    for _ in range(steps):
        g = (z - x) * wb + ((z @ sums.T - u[:, :, :k]) * wu[:, :, :k]) @ sums
        h = np.broadcast_to(curvature, z.shape).copy()
        for j, idx in enumerate(groups, k):
            restricted = z[:, :, idx]
            mx = restricted.max(-1)
            ties = restricted == mx[:, :, None]
            weights = ties * (wu[:, :, j] / ties.sum(2))[:, :, None]
            g[:, :, idx] += weights * (mx - u[:, :, j])[:, :, None]
            h[:, :, idx] += weights
        candidate = z - rate[:, :, None] * (g / h)
        new = objective(candidate)
        accept = new < loss
        rate = np.where(accept, rate, rate * 0.5)
        z = np.where(accept[:, :, None], candidate, z)
        loss = np.minimum(loss, new)
    return z
