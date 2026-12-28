"""Own illustration: range of E[max] and P(max > x) over the Frechet class with Gaussian marginals.
Lower bound in stochastic order: comonotone coupling, P(M<=x)=min_t F_t(x).
Upper bound in stochastic order: 'maximally dependent' coupling, P(M>x)=min(1, sum_t (1-F_t(x)))
(Lai-Robbins 1976 for common marginal; Meilijson-Nadas 1979 general marginals: E M <= inf_a {a + sum_t E(X_t-a)^+}).
"""
import numpy as np
from scipy import stats, optimize, integrate

def emax_bounds(mu, sig, n_mc=400000, seed=0):
    mu = np.asarray(mu, float); sig = np.asarray(sig, float)
    d = len(mu)
    # upper: inf_a a + sum E (X-a)^+ ;  E(X-a)^+ = sig*(phi(z) - z*(1-Phi(z))), z=(a-mu)/sig
    def obj(a):
        z = (a - mu) / sig
        return a + np.sum(sig * (stats.norm.pdf(z) - z * stats.norm.sf(z)))
    res = optimize.minimize_scalar(obj, bounds=(mu.min() - 10 * sig.max(), mu.max() + 10 * sig.max()), method="bounded",
                                   options={"xatol": 1e-10})
    upper = res.fun
    rng = np.random.default_rng(seed)
    # lower: comonotone -> max_t (mu_t + sig_t Z)
    z = rng.standard_normal(n_mc)
    lower = np.mean(np.max(mu[None, :] + sig[None, :] * z[:, None], axis=1))
    # independent
    zz = rng.standard_normal((n_mc // 4, d))
    indep = np.mean(np.max(mu[None, :] + sig[None, :] * zz, axis=1))
    return lower, indep, upper

print("A. identical N(0,1) marginals: E[max] lower (comonotone) / independent / upper (Lai-Robbins)")
for d in (2, 6, 12, 24, 48, 96):
    lo, ind, up = emax_bounds(np.zeros(d), np.ones(d))
    lr = d * stats.norm.pdf(stats.norm.ppf(1 - 1 / d))
    print(f"  d={d:3d}  lower={lo:6.3f}  indep={ind:6.3f}  upper={up:6.3f}  (closed form d*phi(z_(1-1/d))={lr:6.3f})")

print("B. diurnal profile, d=24 hourly steps, mu_t = A*cos(2*pi*(t-18)/24), sigma=1")
for A in (0.0, 1.0, 2.0, 4.0, 8.0):
    t = np.arange(24)
    mu = A * np.cos(2 * np.pi * (t - 18) / 24)
    lo, ind, up = emax_bounds(mu, np.ones(24))
    print(f"  A={A:4.1f}  max_t mu_t={mu.max():5.2f}  lower={lo:6.3f}  indep={ind:6.3f}  upper={up:6.3f}  width={up-lo:5.3f} sigma")

print("C. half-hourly d=48, same profile")
for A in (2.0, 4.0, 8.0):
    t = np.arange(48)
    mu = A * np.cos(2 * np.pi * (t - 36) / 48)
    lo, ind, up = emax_bounds(mu, np.ones(48))
    print(f"  A={A:4.1f}  lower={lo:6.3f}  indep={ind:6.3f}  upper={up:6.3f}  width={up-lo:5.3f} sigma")

print("D. P(max > x): range [max_t p_t, min(1, sum_t p_t)] for equal p_t=p over k competing steps")
for p in (0.01, 0.05, 0.10):
    for k in (4, 12, 24):
        print(f"  p={p:4.2f} k={k:2d}: [{p:4.2f}, {min(1.0, k*p):4.2f}]  independent: {1-(1-p)**k:5.3f}")
