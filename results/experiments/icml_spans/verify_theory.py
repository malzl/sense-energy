"""Finite checks for the information bounds, attainable sets and the two transforms."""

from itertools import product

import numpy as np


def dist(x):
    return sorted(map(tuple, x))


def values(samples, k, d):
    t = samples.shape[1]
    diff = np.arange(t)[None, :] - np.arange(t + 1 - k)[:, None]
    post = np.maximum(0, samples[:, None, :] - d * ((diff >= 0) & (diff < k)))
    return (samples.max(1)[:, None] - post.max(2)).mean(0)


def approximation(y, k):
    # Integer loads in {0,1,2,3}, d=2. All integrands constant on [z,z+1).
    v = values(y, k, 2)
    t = y.shape[1]
    for i in range(len(v)):
        thresholds = np.zeros(t)
        for j in range(i, i + k):
            for z in range(3):
                indicator = (y[:, j] > z) & (y[:, j] <= z + 2)
                others = np.delete((y <= z + thresholds) - 0.5, j, axis=1)
                v[i] -= np.mean(indicator * np.prod(others, axis=1))
            thresholds[j] = 2
    return v


def parity():
    for t in range(2, 11):
        bits = np.array(list(product([0, 1], repeat=t)))
        odd = bits.sum(1) % 2 == 1
        for k in range(1, t // 2 + 1):
            x = bits.copy()
            x[:, :k] += 2
            p = x.copy()
            q = x.copy()
            p[odd] = x[odd, ::-1]
            q[~odd] = x[~odd, ::-1]
            for i in range(t):
                assert dist(np.delete(p, i, axis=1)) == dist(np.delete(q, i, axis=1))
            assert dist(np.sort(p, 1)) == dist(np.sort(q, 1))
            assert dist(np.c_[p.max(1), p.argmax(1)]) == dist(np.c_[q.max(1), q.argmax(1)])
            vp = values(p, k, 2)
            vq = values(q, k, 2)
            assert np.array_equal(vp, vq[::-1])
            assert vp[0] - vp[-1] == 2 ** (-t)
            assert len(vp) <= 2 or vp[1:-1].max() <= 0.5
            v = approximation(p, k)
            assert np.array_equal(v, approximation(q, k))
            for u in (vp, vq):
                assert np.max(abs(v - u)) <= 2 * k * 2 ** (1 - t)


def intervals():
    for t in range(2, 25):
        for h in range(1, t):
            f = np.random.default_rng(t).random((h, t))
            k = np.arange(1, h + 1)[:, None]
            i = np.arange(t)[None, :]
            f[k + i > t] = 0
            fwd = f.cumsum(0)
            for x in range(1, h):
                fwd[x, : t - 1] += fwd[x - 1, 1:]
            u = f.copy()
            for x in range(h - 2, -1, -1):
                u[x, 1:] += u[x + 1, : t - 1]
            rev = np.cumsum(u[::-1], axis=0)[::-1]
            for j, m in np.argwhere(f):
                assert abs(fwd[j, m] - f[(i >= m) & (k + i <= m + j + 1)].sum()) < 1.0e-9
                assert abs(rev[j, m] - f[(i <= m) & (k + i >= m + j + 1)].sum()) < 1.0e-9


def span_rank():
    for t in range(2, 8):
        for h in range(1, t):
            for b in range(1, 5):
                rows = [np.ones(t) * b]
                for k in range(1, h + 1):
                    for i in range(t + 1 - k):
                        for r in range(1, b + 1):
                            v = np.full(t, b - r)
                            v[i : i + k] = b
                            rows.append(v)
                x = np.stack(rows)
                reports = []
                for k in range(1, h + 1):
                    diff = np.arange(t)[None, :] - np.arange(t + 1 - k)[:, None]
                    outside = np.max(x[:, None, :] * ((diff < 0) | (diff >= k)), axis=-1)
                    g = b - outside
                    reports.extend([np.minimum(g, r) for r in range(1, b + 1)])
                values_mat = np.column_stack(reports)
                assert np.linalg.matrix_rank(values_mat) == len(x) - 1


if __name__ == "__main__":
    parity()
    intervals()
    span_rank()
    print("Verified parity constructions, upper estimator, both transforms and report ranks.")
