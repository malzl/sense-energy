"""Development-only feasibility pilot for direct mean, peak and maximum ramp draws.

The paths (p, p-r, max(p-2r,0), ...) and (p, p-r, p, ..., p) attain the
minimum and maximum feasible means. Their convex combinations keep the
first jump of size r, so they also realize every intermediate mean.
"""

import numpy as np
import pandas as pd
from experiments import OUT, SOURCES, boot, collect, member_crps
from headroom import base


def minimum(p, r, h):
    """Sum the positive arithmetic progression, divided by the path length."""
    k = np.floor(np.divide(p, r, out=np.full_like(p, h), where=r > 0)) + 1
    k = k.clip(1, h)
    return (k * p - 0.5 * k * (k - 1) * r) / h


def violations(x, h):
    m, p, r = np.moveaxis(x, -1, 0)
    tol = 1e-10
    return np.stack(
        [
            (r < -tol) | (r > p + tol),
            m < minimum(p, r, h) - tol,
            m > p - r / h + tol,
        ],
        axis=-1,
    )


def clip_mean(x, h):
    m, p, r = x.T
    r = np.minimum(r, p)
    return np.column_stack([m.clip(minimum(p, r, h), p - r / h), p, r])


def clip_peak(x, h):
    m, p, r = x.T
    r = np.minimum(r, h * m)
    k = np.arange(1, h + 1)
    upper = (h * m[:, None] / k + 0.5 * (k - 1) * r[:, None]).min(axis=1)
    return np.column_stack([m, p.clip(np.maximum(r, m + r / h), upper), r])


def project(x, h):
    """Closest feasible triple in Euclidean distance, for infeasible inputs only.

    Check projections onto each facet and each edge ray of the cone.
    At p=1 the lower envelope has corners r=1/j and m=(j+1)/(2h).
    Its other vertices are at r=0 and the upper bound at r=1.
    """
    j = np.arange(1, h)
    rays = np.column_stack([(j + 1) / (2 * h), np.ones_like(j), 1 / j])
    rays = np.vstack((rays, [1, 1, 0], [1 - 1 / h, 1, 1]))
    rays /= np.linalg.norm(rays, axis=1, keepdims=True)
    weights = (x @ rays.T).clip(min=0)
    best = weights.max(axis=1)[:, None] * rays[weights.argmax(axis=1)]
    best_dist = np.square(best - x).sum(axis=1)
    normals = [[1, -k / h, k * (k - 1) / (2 * h)] for k in range(2, h + 1)]
    for normal in np.array([[-1, 1, -1 / h], [0, 1, -1], *normals]):
        normal /= np.linalg.norm(normal)
        delta = x @ normal
        candidate = x - delta[:, None] * normal
        take = (delta**2 < best_dist) & ~violations(candidate, h).any(axis=-1)
        best[take] = candidate[take]
        best_dist[take] = delta[take] ** 2
    return best


def pilot(arg):
    dates, y, active, first, _ = arg
    h = y.shape[1]
    d, ii, t, fc = base(dates, y, active, first)
    t, fc = t[:, h : h + 3], fc[:, h : h + 3]
    direct = (fc[d, None] + t[ii] - fc[ii]).clip(min=0)
    assert not violations(t[d], h).any()
    result = {"direct": member_crps(direct, t[d])}
    for pairing, q in [("paired", direct), ("sorted", np.sort(direct, axis=1))]:
        flags = violations(q, h)
        bad = flags.any(axis=-1)
        result[pairing] = np.column_stack([bad.mean(1), bad.any(1), flags.mean(1)])
        for repair in (clip_mean, clip_peak, project):
            fixed = q.copy()
            if bad.any():
                fixed[bad] = repair(q[bad], h)
                assert not violations(fixed[bad], h).any()
            result[pairing, repair.__name__] = member_crps(fixed, t[d])
    return d, result


def summary(source):
    day, j, group, results = collect(source, pilot, final=False)
    attrs = ["bad_atoms", "bad_cases", "invalid_ramp", "low_mean", "high_mean"]
    rates = {k: results.pop(k).mean(0) for k in ["paired", "sorted"]}
    scores = np.stack(list(results.values()), axis=1)
    scores = np.concatenate([scores, scores.mean(axis=2, keepdims=True)], axis=2)
    n, m, k = scores.shape
    site, rep = boot(scores.reshape(n, -1), day, j, group)
    avg = site.mean(0).reshape(m, k)
    rep = rep.reshape(-1, m, k)
    gain = 100 * (1 - avg / avg[0])
    lo, hi = np.quantile(100 * (1 - rep / rep[:, :1]), [0.025, 0.975], axis=0)
    rows = []
    for i, (pair, method) in enumerate(list(results)[1:], 1):
        for col, target in enumerate(["mean", "peak", "ramp", "average"]):
            rows.append(
                dict(
                    source=source,
                    cases=n,
                    sites=len(site),
                    pairing=pair,
                    repair=method,
                    target=target,
                    **dict(zip(attrs, rates[pair], strict=True)),
                    direct_crps=avg[0, col],
                    fixed_crps=avg[i, col],
                    gain_pct=gain[i, col],
                    lower=lo[i, col],
                    upper=hi[i, col],
                )
            )
    return rows


if __name__ == "__main__":
    frame = pd.DataFrame([row for source in SOURCES for row in summary(source)])
    OUT.mkdir(exist_ok=True, parents=True)
    frame.to_csv(OUT / "feasibility.csv", index=False)
    print(frame[frame.target == "average"].round(5).to_string(index=False))
