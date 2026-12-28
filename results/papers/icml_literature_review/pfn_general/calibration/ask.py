"""Adaptation of AskTwice, arXiv:2612.23306, Algorithm 1 and Appendix B."""

import numpy as np
from scipy.special import eval_hermitenorm, factorial, ndtri, roots_hermitenorm, stdtr

P = np.r_[0.01, np.arange(1, 20) / 20, 0.99]
Z = ndtri(P)


def interp(q, z):
    i = (np.searchsorted(Z, z) - 1).clip(0, len(Z) - 2)
    a = (z - Z[i]) / (Z[i + 1] - Z[i])
    return q[..., i] * (1 - a) + q[..., i + 1] * a


def width(q):
    p = np.array([0.75, 0.9, 0.95])
    i = np.searchsorted(P, p)
    return ((q[..., i] - q[..., -1 - i]) / (2 * ndtri(p))).mean(-1)


def calibrate(q, rho):
    z, w = roots_hermitenorm(64)
    w /= np.sqrt(2 * np.pi)
    H = np.arange(1, 13)
    mat = eval_hermitenorm(H[None], z[:, None]) / np.sqrt(factorial(H))
    a = interp(q, z)
    a -= np.sum(a * w, -1, keepdims=True)
    s = np.sqrt(np.sum(a * a * w, -1, keepdims=True))
    c = (a * w) @ mat / s.clip(min=1e-14)
    prod = c[:, :-1] * c[:, 1:]
    low = np.where(rho < 0, -0.99, 0.0)
    high = np.where(rho < 0, 0.0, 0.999)
    for _ in range(20):
        mid = (low + high) * 0.5
        v = np.zeros_like(mid)
        for coeff in np.moveaxis(prod, -1, 0)[::-1]:
            v = (v + coeff) * mid
        low = np.where(v < rho, mid, low)
        high = np.where(v < rho, high, mid)
    ok = (s[:, 1:, 0] > 1e-12) & (s[:, :-1, 0] > 1e-12)
    return np.where(ok, (low + high) * 0.5, rho)


def forecasts(context, raw, levels, n, rng):
    # Clip only the sampled output for increments, as they live on a different scale.
    k = np.abs(levels[None] - P[:, None]).argmin(-1)
    np.testing.assert_allclose(levels[k], P)
    a = raw[:, 0][..., k]
    diff = raw[:, 1][..., k]
    lo = np.nanmin(context, axis=1)[:, None, None]
    hi = np.nanmax(context, axis=1)[:, None, None]
    lo, hi = lo - 3 * (hi - lo), hi + 3 * (hi - lo)
    a = a.clip(lo, hi)
    std = width(a)
    scales = np.stack([std[:, :-1], std[:, 1:], width(diff)[:, 1:]])
    x, y, d = scales / np.maximum(scales.max(0), 1e-20)
    rho = ((x * x + y * y - d * d) / (2 * x * y + 1e-9)).clip(-0.99, 0.999)
    r = calibrate(a, rho)
    draws = rng.standard_normal((len(a), n, a.shape[1]))
    for j in range(1, draws.shape[-1]):
        t = r[:, None, j - 1]
        draws[:, :, j] = draws[:, :, j - 1] * t + np.sqrt(1 - t * t) * draws[:, :, j]
    draws /= np.sqrt(rng.chisquare(8, size=draws.shape[:2] + (1,)) / 8)
    z = ndtri(stdtr(8, draws).clip(1e-12, 1 - 1e-12))
    i = (np.searchsorted(Z, z) - 1).clip(0, len(Z) - 2)
    w = (z - Z[i]) / (Z[i + 1] - Z[i])
    q = a.transpose(0, 2, 1)
    v = (
        np.take_along_axis(q, i, axis=1) * (1 - w) + np.take_along_axis(q, i + 1, axis=1) * w
    ).clip(lo, hi)
    return v, draws


if __name__ == "__main__":
    a = np.broadcast_to(Z, (3, 6, len(Z)))
    t = np.linspace(-0.9, 0.98, 15).reshape(3, 5)
    np.testing.assert_allclose(calibrate(a, t), t, atol=2.0e-6)
    np.testing.assert_allclose(width(a), 1)
    print("Gaussian width and inverse correlation checks passed")
