"""Assignment and scoring functions shared with the public-panel experiment. The daily extension uses 48 half hours."""

import numpy as np
import numba
from scipy.optimize import minimize


@numba.njit
def assign(values, preferred, cap):
    # For each descending value, select the largest available request that can receive it.
    n = len(values)
    ids = np.argsort(values)
    locked = values >= cap
    z = values.copy()
    for a in range(n - 1, -1, -1):
        v = values[ids[a]]
        if v >= cap[ids[a]]:
            continue
        pos = -1
        for b in range(n):
            if not locked[b] and cap[b] > v:
                if pos < 0 or preferred[b] > preferred[pos]:
                    pos = b
        assert pos >= 0
        z[pos] = v
        locked[pos] = True
    return z


@numba.njit
def step(x, cap, strength, niter, goal):
    # Total squared first differences, plus a quadratic cost for departures from x.
    n, m, d = x.shape
    p = x.copy()
    a = np.empty(m)
    for i in range(n):
        for epoch in range(niter):
            for parity in (0, 1):
                for t in range(parity, d, 2):
                    for j in range(m):
                        if strength < 0.0:
                            a[j] = goal[i, j, t]
                        else:
                            g = (p[i, j, t - 1] if t > 0 else 0.0) + (
                                p[i, j, t + 1] if t < d - 1 else 0.0
                            )
                            a[j] = g + strength * x[i, j, t]
                    p[i, :, t] = assign(p[i, :, t], a, cap[i])
    return p


def laws(x, power, seed):
    peak = x.max(-1)
    c = peak - power
    yield x
    yield step(x, c, 12.0, 1, x)
    yield step(x, c, 3.0, 1, x)
    v = step(x, c, 0.0, 1, x)
    yield v
    yield step(v, c, 0.0, 1, x)
    rng = np.random.default_rng(seed)
    yield step(x, c, -1.0, 1, rng.normal(size=x.shape))
    yield step(x, c, -1.0, 1, np.broadcast_to(peak[:, :, None], x.shape).copy())
    # Mix some of the original order with the common factor or local noise.
    yield step(
        x, c, -1.0, 1, x + 0.50 * rng.normal(size=x.shape) * x.std(1, keepdims=True)
    )
    yield step(x, c, -1.0, 1, x + 1.50 * peak[:, :, None])


def quantities(z):
    """Last axis is time. A ramp is the largest absolute difference of successive readings."""
    return np.stack(
        (z.max(-1), z.mean(-1), np.abs(np.diff(z, axis=-1)).max(-1)), axis=-1
    )


def allowance(x, budget):
    """Derive the largest reduction of the peak under a power limit of .2."""
    if not budget:
        return 0.20
    a = np.sort(x, axis=-1)[..., ::-1]
    terrain = (np.cumsum(a, axis=-1) - (0.8 if x.shape[-1] == 48 else 0.4)) / np.arange(
        1, x.shape[-1] + 1
    )
    bound = np.maximum(0.0, np.maximum(a[..., 0] - 0.2, terrain.max(-1)))
    # Retain exact ties in the presence of floating-point cancellation.
    return np.nextafter(a[..., 0] - bound, np.inf)


def block_reductions(x):
    """Peak reductions at all starts and durations, from maxima outside each block."""
    top = x.max(-1, keepdims=True)
    prefix = np.maximum.accumulate(x, axis=-1)
    suffix = np.maximum.accumulate(x[..., ::-1], axis=-1)[..., ::-1]
    z = np.zeros_like(top)
    gain = []
    for duration in (2, 4):
        k = duration * (2 if x.shape[-1] == 48 else 1)
        earlier = np.concatenate((z, prefix[..., :-k]), axis=-1)
        later = np.concatenate((suffix[..., k:], z), axis=-1)
        gain.append(np.minimum(0.40 / duration, top - np.maximum(earlier, later)))
    return np.concatenate(gain, axis=-1)


@numba.njit
def grams(a, y):
    """a[i,k,j,r] sorted scenarios. Q_ab=E|Xa-y|/2+E|Xb-y|/2-E|Xa-Xb|/2.
    Exact CRPS of a discrete mixture = w.T @ Q @ w for unit sum weights.
    Evaluate all pair distances by a two-sample scan after sorting.
    """
    n, h, p, m = a.shape
    Q = np.empty((n, h, p, p))
    for i in range(n):
        for k in range(h):
            ae = np.empty(p)
            for u in range(p):
                total = 0.0
                for j in range(m):
                    total += abs(a[i, k, u, j] - y[i, k])
                ae[u] = total / m
            for u in range(p):
                for v in range(u + 1):
                    j = 0
                    corr = 0.0
                    dist = 0.0
                    for r in range(m):
                        x = a[i, k, u, r]
                        while j < m and a[i, k, v, j] <= x:
                            corr += a[i, k, v, j]
                            j += 1
                        dist += (2 * j - m) * x - 2 * corr
                    for r in range(m):
                        dist += m * a[i, k, v, r]
                    f = 0.5 * (ae[u] + ae[v] - dist / (m * m))
                    Q[i, k, u, v] = f
                    Q[i, k, v, u] = f
    return Q


def solve(q):
    p = q.shape[-1]
    ans = minimize(
        lambda x: x @ q @ x,
        np.ones(p) / p,
        jac=lambda x: 2 * q @ x,
        method="SLSQP",
        bounds=[(0.0, 1.0)] * p,
        constraints=[
            dict(type="eq", fun=lambda x: x.sum() - 1, jac=lambda x: np.ones_like(x))
        ],
        options={"ftol": 1.0e-13, "maxiter": 250},
    )
    assert ans.success, ans.message
    return ans.x


def matrices(data, kind, train):
    x, y = data["h"], data["y"]
    out = []
    for lo in range(0, len(x), 96):
        z = x[lo : lo + 96]
        p = -np.inf if kind == "free" else allowance(z, kind == "budget")
        floor = z.max(-1, keepdims=True) - np.asarray(p)[..., None]
        margins = np.sort(z, axis=1)
        vals = []
        for a in laws(z, p, lo + (413 if train else 1709)):
            assert np.array_equal(np.sort(a, axis=1), margins)
            if kind != "free":
                np.testing.assert_allclose(
                    np.maximum(z, floor), np.maximum(a, floor), atol=1e-10, rtol=0
                )
            vals.append(quantities(a))
        s = np.ascontiguousarray(np.stack(vals, 1).transpose(0, 3, 1, 2))
        s.sort(-1)
        out.append(grams(s, quantities(y[lo : lo + 96])))
    return np.concatenate(out)


def mass(d):
    _, ii, cnt = np.unique(d["series"], return_inverse=True, return_counts=True)
    return 1 / (len(cnt) * cnt[ii])
