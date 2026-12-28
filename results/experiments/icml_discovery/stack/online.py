"""Combine complete forecast distributions online. Full feedback with a conservative two-day lag."""

import sys, os
from pathlib import Path

ROOT = Path(__file__).parent.resolve()
sys.path.insert(0, str(ROOT.parent / "dependence"))
from joint_pool import *
from probes import assess, NAMES


# Ridge regularisation of the vector of weights. The centre reflects the trained distribution.
# Inputs q are Gram matrices of the score. Gradients are available only after outcomes arrive.
@numba.njit
def qp(A, base, lam):
    # Solve the exact strongly convex quadratic on the simplex via an active set.
    n = len(base)
    H = A - A[0:1, :] - A[:, 0:1] + A[0, 0] + lam * np.eye(n)
    v = lam * base - (A[:, 0] - A[0, 0])
    active = np.ones(n, dtype=np.bool_)
    x = np.ones(n) / n
    for _ in range(10 * n):
        ii = np.flatnonzero(active)
        k = len(ii)
        z = np.empty((k + 1, k + 1))
        z[:k, k] = 1.0
        z[k, :k] = 1.0
        z[k, k] = 0.0
        for i in range(k):
            for j in range(k):
                z[i, j] = H[ii[i], ii[j]]
        b = np.ones(k + 1)
        b[:k] = v[ii]
        w = np.linalg.solve(z, b)
        alpha = 1.0
        pivot = -1
        for i in range(k):
            if w[i] < -1.0e-10:
                a = x[ii[i]] / (x[ii[i]] - w[i])
                if a < alpha:
                    alpha = a
                    pivot = ii[i]
        x *= 1 - alpha
        x[ii] += w[:k] * alpha
        if pivot >= 0:
            x[pivot] = 0.0
            active[pivot] = False
            continue
        reduced = H @ x - v + w[k]
        reduced[active] = np.inf
        if reduced.min() >= -1.0e-8:
            x = np.maximum(x, 0.0)
            return x / x.sum()
        active[reduced.argmin()] = True
    raise ValueError("active set failed")


def stream(meta, U, lag=2):
    # Each list of indices refers to a different stream. Only completed outcomes enter the fit.
    for j in meta.j.unique():
        idx = np.flatnonzero(meta.j.to_numpy() == j)
        idx = idx[np.argsort(meta.day.to_numpy()[idx])]
        times = meta.day.to_numpy()[idx]
        assert np.all(np.diff(times) > 0)
        seen = np.searchsorted(times, times - lag, side="right")
        assert np.all(seen <= np.arange(len(idx)))
        yield idx, seen


def online(U, meta, base, lam, rolling=0):
    out = np.empty((len(U), len(base)))
    for idx, seen in stream(meta, U):
        c = np.concatenate([np.zeros((1,) + U.shape[1:]), np.cumsum(U[idx], 0)])
        for k, r in zip(idx, seen):
            a = c[r] - (c[max(0, r - rolling)] if rolling else 0)
            out[k] = qp(a, base, lam)
    return out


def weight_tensor(v, U):
    # Add a new expert that itself predicts a convex combination of the original laws.
    n, k = v.shape
    x = np.concatenate([np.broadcast_to(np.eye(k), (n, k, k)), v[:, None, :]], 1)
    return x, x @ U @ x.transpose(0, 2, 1)


def run(task):
    configure()
    train, test, a, t, x, Q, b, z, x1, R = inputs(task)
    m = mass(train)
    scl = np.einsum("i,ih->h", m, Q[:, :, 0, 0])
    B = (Q / scl[None, :, None, None]).mean(1)
    C = (R / scl[None, :, None, None]).mean(1)
    hist = np.zeros(len(PATS))
    hist[0] = 1
    global_fit = solve(np.einsum("i,ijk->jk", m, B))

    def adapt(X, Z, F, m):
        return np.mean([network(X, Z, F, m, seed) for seed in (413, 103, 1709)], axis=0)

    # Test-time selection of weights uses no same-day measurements. Only validation is used to
    # choose the ridge penalty and the number of earlier outcomes.
    full, ai, bi = split(task)
    elig = fit_indices(task, full)
    trainrows = np.flatnonzero(np.isin(elig, ai))
    valrows = np.flatnonzero(np.isin(elig, bi))
    y = train.iloc[valrows].reset_index(drop=True)
    mi = mass(train.iloc[trainrows])
    scl0 = np.einsum("i,ih->h", mi, Q[trainrows, :, 0, 0])
    L = (Q / scl0[None, :, None, None]).mean(1)
    v = adapt(x[trainrows], x[valrows], L[trainrows], mi)
    D, H = weight_tensor(v, L[valrows])
    prior = np.eye(len(hist) + 1)[-1]
    fits = []
    for lam in (0.25, 2.0, 16.0, 128.0, 1.0e5):
        for roll in (0, 28):
            w = online(H, y, prior, lam, roll)
            losses = np.einsum("ij,ijk,ik->i", w, H, w)
            fits.append(dict(task=task, lambda_ridge=lam, days=roll, crps=mass(y) @ losses))
    val = pd.DataFrame(fits).sort_values("crps")
    val.to_csv(ROOT / (task + "_validation.csv"), index=False)
    pick = val.iloc[0]
    print(task, pick.to_dict(), flush=True)
    adaptive = adapt(x, x1, B, m)
    E, V = weight_tensor(adaptive, C)
    sel = online(V, test, prior, pick.lambda_ridge, int(pick.days))
    fast = online(V, test, prior, 2, 0)
    # Verify a KKT solution against a separate constrained solver at a representative issue.
    analytic = qp(V.sum(0), prior, 2)
    u = solve(
        V.sum(0) / len(V) + 2 / len(V) * (np.eye(len(prior)) - prior[None, :] - prior[:, None])
    )
    np.testing.assert_allclose(analytic, u, atol=2e-4)
    wm = lambda w: np.einsum("ij,ijk->ik", w, E)
    W = {
        "history": np.tile(hist, (len(test), 1)),
        "fixed": np.tile(global_fit, (len(test), 1)),
        "nested": adaptive,
        "direct": wm(sel),
        "full_feedback": wm(fast),
        "no_network": online(C, test, hist, 2),
    }
    # Off-line within-site stacking is an additional comparator.
    w = np.tile(global_fit, (len(test), 1))
    for j in test.j.unique():
        w[test.j == j] = qp(B[train.j == j].sum(0), global_fit, 2)
    W["static_site"] = w
    F = np.concatenate([R, assess(task, b)], 1)
    scores = {}
    for name, w in W.items():
        assert w.min() >= -1.0e-9 and np.allclose(w.sum(1), 1)
        pred = np.einsum("ij,ihjk,ik->ih", w, F, w)
        scores[name] = {metric: 100 * pred[:, j] for j, metric in enumerate(KEYS + NAMES)}
        scores[name]["scaled_mean"] = (pred[:, :3] / scl).mean(1)
    rename = {"fixed": "global_pool", "nested": "adaptive", "direct": "lagged_stack"}
    tab = comparisons(task, test, scores, 14).replace({"method": rename, "ref": rename})
    tab["skill"] = 100 * (1 - tab["mean"] / tab["ref_mean"])
    tab.to_csv(ROOT / (task + "_online.csv"), index=False)
    print(
        task,
        tab.query('ref=="history" and metric=="scaled_mean"')[["method", "skill"]].to_string(
            index=False
        ),
        flush=True,
    )


if __name__ == "__main__":
    run(sys.argv[1])
