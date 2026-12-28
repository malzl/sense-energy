"""Numerical check of two own sketches (T2, T3) with Gaussian marginals.
T2: the 'maximally dependent' coupling for unequal marginals attains E max = min_c {c + sum E(X_t-c)^+}.
T3: argmin_a W(a) s.t. sum a<=B, a>=0, W(a)=min_c{c+sum E(X_t-a_t-c)^+}, equals a_t=(Q_t(1-mu)-c)^+.
"""
import numpy as np
from scipy import stats, optimize

rng = np.random.default_rng(1)
d = 8
mu = rng.normal(0, 1.5, d); sig = rng.uniform(0.5, 1.5, d)

def call(k, m, s):  # E (X-k)^+ for X~N(m,s)
    z = (k - m) / s
    return s * (stats.norm.pdf(z) - z * stats.norm.sf(z))

def W(a):
    f = lambda c: c + np.sum(call(a + c, mu, sig))
    r = optimize.minimize_scalar(f, bounds=(-30, 30), method="bounded", options={"xatol": 1e-12})
    return r.fun, r.x

# ---- T2: simulate the coupling
ub, astar = W(np.zeros(d))
q = stats.norm.sf((astar - mu) / sig)           # P(X_t > a*), sums to 1
print("sum of exceedance probs at a*:", q.sum())
n = 2_000_000
piece = rng.choice(d, size=n, p=q / q.sum())
u = rng.uniform(size=(n, d))
Fa = stats.norm.cdf((astar - mu) / sig)
# default: every coordinate conditioned below a*; the piece's coordinate conditioned above a*
p = u * Fa[None, :]
rows = np.arange(n)
p[rows, piece] = Fa[piece] + u[rows, piece] * (1 - Fa[piece])
x = mu[None, :] + sig[None, :] * stats.norm.ppf(p)
print("T2  bound:", round(ub, 4), " simulated E max under coupling:", round(x.max(axis=1).mean(), 4))
# marginal check on two coordinates
for j in (0, 3):
    print(f"    coord {j}: sim mean/sd {x[:, j].mean():.3f}/{x[:, j].std():.3f}  target {mu[j]:.3f}/{sig[j]:.3f}")

# ---- T3: numeric optimum vs closed form
B = 3.0
obj = lambda v: v[-1] + np.sum(call(v[:-1] + v[-1], mu, sig))
cons = [{"type": "ineq", "fun": lambda v: B - np.sum(v[:-1])}]
bnds = [(0, None)] * d + [(None, None)]
best = None
for s in range(8):
    v0 = np.r_[rng.uniform(0, B / d, d), astar]
    r = optimize.minimize(obj, v0, bounds=bnds, constraints=cons, method="SLSQP", options={"ftol": 1e-13, "maxiter": 2000})
    if best is None or r.fun < best.fun:
        best = r
a_num, c_num = best.x[:-1], best.x[-1]

def closed(m_c):
    m, c = m_c
    m = min(max(m, 1e-9), 1 - 1e-9)
    Q = mu + sig * stats.norm.ppf(1 - m)
    a = np.maximum(Q - c, 0)
    return [a.sum() - B, np.sum(stats.norm.sf((a + c - mu) / sig)) - 1.0]
sol = optimize.fsolve(closed, [0.2, astar - 0.5], full_output=True)
m_cf, c_cf = sol[0]
a_cf = np.maximum(mu + sig * stats.norm.ppf(1 - m_cf) - c_cf, 0)
print("T3  numeric  value:", round(best.fun, 6), " c:", round(c_num, 4))
print("T3  closed   value:", round(obj(np.r_[a_cf, c_cf]), 6), " c:", round(c_cf, 4), " mu:", round(m_cf, 4), " residuals:", np.round(sol[1]["fvec"], 8))
print("    a numeric:", np.round(a_num, 3))
print("    a closed :", np.round(a_cf, 3))
print("    no-action worst-case peak:", round(ub, 4))
