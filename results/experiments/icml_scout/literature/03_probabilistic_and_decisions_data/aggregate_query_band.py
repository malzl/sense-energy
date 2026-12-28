"""Illustration for the literature notes (own derivation, not a cited result).

Question: how much of the post-discharge peak is left open by (i) per-step marginals only and
(ii) per-step marginals plus three window-maximum laws (inside window, outside window, whole day),
which is what a horizon-aggregation head of the Chronos-3 kind could in principle supply.

Synthetic day: 48 half-hourly steps, sinusoidal mean, unit-variance Gaussian AR(1) errors.
Action: constant discharge of power p on a contiguous window W centred on the mean peak.
Z = max( max_{t in W} (Y_t - p), max_{t not in W} Y_t ).

Bounds used
  marginals only : comonotone lower bound and Meilijson-Nadas upper bound on E[Z]
  three maxima   : with A = max_W Y, B = max_{W^c} Y, delta(x) = P(max(A, B) <= x),
                   max(delta(x), delta(x+p) - (F_B(x+p) - F_B(x))) <= P(Z <= x) <= min(F_B(x), delta(x+p)).
All laws of maxima are taken from the simulated truth (a perfect aggregation head).
"""
import math
import numpy as np

rng = np.random.default_rng(0)
D, N = 48, 400_000


def phi(k):
    return np.exp(-0.5 * k * k) / math.sqrt(2 * math.pi)


def Phi(k):
    return 0.5 * (1 + np.vectorize(math.erf)(k / math.sqrt(2)))


def mn_upper(mu):
    """min_c { c + sum_t E (mu_t + eps - c)^+ } for unit-variance Gaussian eps."""
    cs = np.linspace(mu.min() - 6, mu.max() + 6, 4001)
    k = mu[None, :] - cs[:, None]
    val = cs + (phi(k) + k * Phi(k)).sum(axis=1)
    return val.min()


def simulate(rho, amp):
    t = np.arange(D)
    mean = amp * np.sin(np.pi * (t - 12) / 36).clip(min=-1)  # broad daytime hump
    e = np.empty((N, D))
    e[:, 0] = rng.standard_normal(N)
    s = math.sqrt(1 - rho ** 2)
    for j in range(1, D):
        e[:, j] = rho * e[:, j - 1] + s * rng.standard_normal(N)
    return mean, mean + e


def expected_from_cdf(grid, cdf):
    # E[Z] = x0 + int_{x0}^{inf} (1 - G(x)) dx on a grid that starts below the support
    return grid[0] + np.trapezoid(1 - cdf, grid)


rows = []
for rho in (0.0, 0.6, 0.9, 0.98):
    for amp in (2.0, 4.0):
        mean, y = simulate(rho, amp)
        peak_t = int(mean.argmax())
        for L, p in ((4, 1.0), (8, 1.0), (8, 2.0), (16, 2.0)):
            w = np.zeros(D, bool)
            w[max(0, peak_t - L // 2): peak_t - L // 2 + L] = True
            a = np.where(w, p, 0.0)
            A = y[:, w].max(axis=1)
            B = y[:, ~w].max(axis=1)
            M = np.maximum(A, B)
            Z = np.maximum(A - p, B)
            ez_true, em_true = Z.mean(), M.mean()
            # marginals only
            lo_marg = (mean - a).max()            # comonotone coupling
            hi_marg = mn_upper(mean - a)          # maximally dependent coupling
            # three window maxima
            grid = np.linspace(min(Z.min(), M.min()) - 0.5, M.max() + p + 0.5, 3000)
            Bs, Ms = np.sort(B), np.sort(M)
            FB = lambda x: np.searchsorted(Bs, x, side="right") / N
            dl = lambda x: np.searchsorted(Ms, x, side="right") / N
            g_lo = np.maximum(dl(grid), dl(grid + p) - (FB(grid + p) - FB(grid)))
            g_hi = np.minimum(FB(grid), dl(grid + p))
            ez_hi3 = expected_from_cdf(grid, g_lo)
            ez_lo3 = expected_from_cdf(grid, g_hi)
            rows.append((rho, amp, L, p, em_true, ez_true, em_true - ez_true,
                         lo_marg, hi_marg, hi_marg - lo_marg, ez_lo3, ez_hi3, ez_hi3 - ez_lo3))

hdr = ("rho", "amp", "L", "p", "E[M]", "E[Z]", "reduction", "marg_lo", "marg_hi", "marg_width",
       "agg3_lo", "agg3_hi", "agg3_width")
print(" ".join(f"{h:>10s}" for h in hdr))
for r in rows:
    print(" ".join(f"{v:10.3f}" for v in r))
