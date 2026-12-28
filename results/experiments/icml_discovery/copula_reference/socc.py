"""Static and rolling SOCC rank searches on Chronos-2 hourly quantiles.

Adapt Lakatos (2026, arXiv:2610.24591v2), Algorithm 1 to 168 temporal
coordinates. No output contains forecasts or labels. Changes in score are
computed exactly using only distances and difference pairs touched by a swap.
"""

# ruff: noqa: E402
import os

for lib in ("OMP", "OPENBLAS", "MKL", "NUMEXPR", "NUMBA"):
    os.environ[lib + "_NUM_THREADS"] = "1"
os.environ["CUDA_VISIBLE_DEVICES"] = ""
import numpy as np
from numba import njit
from scipy.spatial.distance import pdist


def apply(sorted_h, ranks):
    return np.take_along_axis(sorted_h, ranks[None], axis=1)


def shuffle(observations):
    return observations.argsort(axis=0, kind="stable").argsort(axis=0, kind="stable")


def direct(h, y, adjacent=False):
    # Independent score implementation. Scale Euclidean distances by sqrt(D)
    # and take the mean across unique time pairs; normalisation cancels both.
    n, m, d = h.shape
    es = (
        np.linalg.norm(h - y[:, None], axis=2).mean(axis=1)
        - np.array([pdist(x).sum() for x in h]) / m**2
    ) / np.sqrt(d)
    if adjacent:
        error = np.abs(np.diff(y, axis=1)) - np.abs(np.diff(h, axis=2)).mean(1)
        return es, np.mean(error**2, axis=1)
    vs = []
    for x, z in zip(h, y, strict=True):
        p = pdist(z[:, None], "cityblock")
        q = sum(pdist(a[:, None], "cityblock") for a in x) / m
        vs.append(((q - p) ** 2).mean())
    return es, np.asarray(vs)


@njit
def initialise(a, y, adjacent):
    # a is [member, coordinate, observation]. y is [coordinate, observation].
    m, d, n = a.shape
    dist = np.zeros((m, m + 1, n))
    v = np.zeros((d, d, n))
    for j in range(m):
        for k in range(d):
            for i in range(n):
                dist[j, m, i] += (a[j, k, i] - y[k, i]) ** 2
        for ell in range(j):
            for k in range(d):
                for i in range(n):
                    dist[j, ell, i] += (a[j, k, i] - a[ell, k, i]) ** 2
            dist[ell, j] = dist[j, ell]
    for k in range(d):
        for t in range(max(k - 1, 0) if adjacent else 0, k):
            for j in range(m):
                for i in range(n):
                    v[k, t, i] += abs(a[j, k, i] - a[j, t, i])
            for i in range(n):
                v[k, t, i] = v[k, t, i] / m - abs(y[k, i] - y[t, i])
                v[t, k, i] = v[k, t, i]
    return dist, v


@njit
def search(a, y, rank, proposals, adjacent):
    m, d, n = a.shape
    dist, v = initialise(a, y, adjacent)
    first, second, vs = 0.0, 0.0, 0.0
    for j in range(m):
        for i in range(n):
            first += np.sqrt(dist[j, m, i])
        for ell in range(j):
            for i in range(n):
                second += np.sqrt(dist[j, ell, i])
    for k in range(d):
        for t in range(max(k - 1, 0) if adjacent else 0, k):
            for i in range(n):
                vs += v[k, t, i] ** 2
    es = first / m - second / m**2
    assert min(es, vs) > 0.0
    de = np.empty((m + 1, n))
    dv = np.empty((d, n))
    accepted = 0
    e0 = es
    v0 = vs
    for k, r, s in proposals:
        # A swap preserves the distance between r and s. For every other
        # member and the verifying observation, the squared distances
        # change by delta for r and by minus delta for s.
        derr = 0.0
        for ell in range(m + 1):
            if ell in (r, s):
                continue
            delta_sum = 0.0
            for i in range(n):
                x, z = a[r, k, i], a[s, k, i]
                o = y[k, i] if ell == m else a[ell, k, i]
                q = (z - x) * (z + x - 2 * o)
                de[ell, i] = q
                u = dist[r, ell, i]
                w = dist[s, ell, i]
                delta_sum += (
                    np.sqrt(max(0.0, u + q))
                    + np.sqrt(max(0.0, w - q))
                    - np.sqrt(max(0.0, u))
                    - np.sqrt(max(0.0, w))
                )
            derr += delta_sum / m if ell == m else -delta_sum / m**2
        diff = 0.0
        for t in range(max(0, k - 1) if adjacent else 0, min(d, k + 2) if adjacent else d):
            if t == k:
                continue
            for i in range(n):
                x, z = a[r, k, i], a[s, k, i]
                u, w = a[r, t, i], a[s, t, i]
                b = (abs(z - u) + abs(x - w) - abs(x - u) - abs(z - w)) / m
                dv[t, i] = b
                diff += b * (2 * v[k, t, i] + b)
        if derr / e0 + diff / v0 < 0:
            es += derr
            vs += diff
            accepted += 1
            for ell in range(m + 1):
                if ell in (r, s):
                    continue
                for i in range(n):
                    dist[r, ell, i] += de[ell, i]
                    dist[s, ell, i] -= de[ell, i]
                    if ell < m:
                        dist[ell, r, i] = dist[r, ell, i]
                        dist[ell, s, i] = dist[s, ell, i]
            for t in range(max(0, k - 1) if adjacent else 0, min(d, k + 2) if adjacent else d):
                if t == k:
                    continue
                for i in range(n):
                    v[k, t, i] += dv[t, i]
                    v[t, k, i] = v[k, t, i]
            for i in range(n):
                a[r, k, i], a[s, k, i] = a[s, k, i], a[r, k, i]
            rank[r, k], rank[s, k] = rank[s, k], rank[r, k]
    return rank, accepted, es / e0, vs / v0


def solve(h, y, rank, rng, steps=50000, check=False, adjacent=False):
    n, m, d = h.shape
    proposals = np.column_stack(
        [rng.integers(0, d, steps), rng.integers(0, m, steps), rng.integers(0, m - 1, steps)]
    )
    proposals[:, 2] += proposals[:, 2] >= proposals[:, 1]
    q = apply(h, rank)
    a = np.ascontiguousarray(q.transpose(1, 2, 0))
    fit, k, es, vs = search(a, np.ascontiguousarray(y.T), rank.copy(), proposals, adjacent)
    np.testing.assert_array_equal(
        np.sort(fit, axis=0), np.broadcast_to(np.arange(m)[:, None], (m, d))
    )
    np.testing.assert_array_equal(apply(h, fit), a.transpose(2, 0, 1))
    assert es + vs <= 2 + 1e-10
    if check:
        s = np.array([p.mean() for p in direct(q, y, adjacent)])
        checks = np.array([p.mean() for p in direct(apply(h, fit), y, adjacent)])
        np.testing.assert_allclose(checks / s, [es, vs], atol=5e-10, rtol=0.0)
    return fit, k, es, vs


def unit_test(adjacent=False):
    rng = np.random.default_rng(413)
    for n, m, d in [(6, 4, 8), (9, 6, 9)]:
        h = np.sort(rng.normal(size=(n, m, d)), axis=1)
        y = rng.normal(size=(n, d))
        rank = shuffle(y[:m])
        fit, _, _, _ = solve(
            h, y, rank, np.random.default_rng(123), steps=120, check=True, adjacent=adjacent
        )
        s = np.array([p.mean() for p in direct(apply(h, rank), y, adjacent)])
        gen = np.random.default_rng(123)
        proposals = np.column_stack(
            [gen.integers(0, d, 120), gen.integers(0, m, 120), gen.integers(0, m - 1, 120)]
        )
        proposals[:, 2] += proposals[:, 2] >= proposals[:, 1]
        loss = 1.0
        for k, r, t in proposals:
            trial = rank.copy()
            trial[r, k], trial[t, k] = trial[t, k], trial[r, k]
            score = (np.array([p.mean() for p in direct(apply(h, trial), y, adjacent)]) / s).mean()
            if score < loss:
                loss = score
                rank = trial
        np.testing.assert_array_equal(rank, fit)
    print("Both random searches matched brute force.", flush=True)


if __name__ == "__main__":
    import time

    unit_test()
    g = np.random.default_rng(7)
    a = np.sort(g.uniform(size=(52, 28, 168)), axis=1)
    y = g.uniform(size=(52, 168))
    start = time.monotonic()
    ans = solve(a, y, shuffle(y[:28]), g, 50000, True)
    print(time.monotonic() - start, ans[1:], flush=True)
