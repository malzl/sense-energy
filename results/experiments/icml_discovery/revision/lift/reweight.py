"""Fit masses on unaltered trajectories to two separately recalibrated marginal CDFs.

Run joint.py first with --work PRIVATE. Pass the same arguments to this file,
with --output changed to the directory for the reweighting tables. Example:
python reweight.py --data DATA --paths PATHS --work PRIVATE --output RESULTS sites
"""

import os

for lib in ("OMP", "MKL", "OPENBLAS", "NUMEXPR"):
    os.environ[lib + "_NUM_THREADS"] = "1"
os.environ.setdefault("NUMBA_NUM_THREADS", "4")
from transport import inputs, prepare, cli, mass, weighted, ramp
from joint import recalibrate
import numpy as np
from numba import njit, prange
import pandas as pd


@njit
def gradient(w, order, width, target, g, buf):
    # Both recalibrated laws are supported on the original empirical atoms.
    # Integrate the CDF discrepancy exactly on every interval between atoms.
    n = len(w)
    g[:] = 0.0
    value = 0.0
    for h in range(2):
        c = 0.0
        for k in range(n - 1):
            c += w[order[h, k]]
            z = c - target[h, k]
            buf[k] = width[h, k] * z
            value += buf[k] * z
        s = 0.0
        for k in range(n - 2, -1, -1):
            s += 2 * buf[k]
            g[order[h, k]] += s
    return value


@njit
def project(y, g, step, out):
    # Euclidean projection onto the simplex by removing inactive entries.
    total = 0.0
    n = len(y)
    for i in range(n):
        out[i] = y[i] - step * g[i]
        total += out[i]
    p = n
    while True:
        theta = (total - 1) / p
        total = 0.0
        count = 0
        for i in range(n):
            if out[i] > theta:
                count += 1
                total += out[i]
        # At exact threshold ties, floating point rounding can re-admit a zero.
        if count >= p:
            break
        p = count
    for i in range(n):
        out[i] = max(0.0, out[i] - theta)


@njit
def solve(order, width, target, max_iter=6000, tol=1.0e-9):
    n = order.shape[1]
    # Trace of the Hessian projected onto the zero-sum subspace bounds its norm.
    lip = 0.0
    for h in range(2):
        for k in range(n - 1):
            lip += 2 * width[h, k] * (k + 1) * (n - k - 1) / n
    w = np.full(n, 1.0 / n)
    y = w.copy()
    new = np.empty(n)
    g = np.empty(n)
    buf = np.empty(n)
    best = w.copy()
    initial = gradient(w, order, width, target, g, buf)
    val = initial
    lower = 0.0
    if lip <= 0.0:
        return best, initial, val, 0.0, 0
    t = 1.0
    for it in range(1, max_iter + 1):
        gradient(y, order, width, target, g, buf)
        project(y, g, 1.0 / lip, new)
        restart = 0.0
        for i in range(n):
            restart += (y[i] - new[i]) * (new[i] - w[i])
        if restart > 0.0:
            t = 1.0
        tn = 0.5 * (1 + np.sqrt(1 + 4 * t * t))
        beta = (t - 1) / tn
        for i in range(n):
            y[i] = new[i] + beta * (new[i] - w[i])
            w[i] = new[i]
        t = tn
        if it % 20 == 0 or it == max_iter:
            obj = gradient(w, order, width, target, g, buf)
            fw = 0.0
            small = g[0]
            for i in range(n):
                fw += w[i] * g[i]
                small = min(small, g[i])
            fw -= small
            # Every tangent plane gives a valid global lower bound.
            lower = max(lower, obj - fw)
            if obj < val:
                val = obj
                best[:] = w
            if val - lower <= tol:
                break
    return best, initial, val, max(0.0, val - lower), it


@njit(parallel=True)
def fit(m, r, q, a):
    rows, n = m.shape
    weights = np.empty((rows, n))
    info = np.empty((rows, 4))
    for k in prange(rows):
        order = np.empty((2, n), dtype=np.int64)
        widths = np.empty((2, n - 1))
        targets = np.empty((2, n - 1))
        for h in range(2):
            x = m[k] if h == 0 else r[k]
            z = np.sort(q[k] if h == 0 else a[k])
            ix = np.argsort(x)
            order[h, :] = ix
            for j in range(n - 1):
                widths[h, j] = x[ix[j + 1]] - x[ix[j]]
                targets[h, j] = np.searchsorted(z, x[ix[j]], side="right") / n
        w, initial, value, gap, it = solve(order, widths, targets)
        weights[k, :] = w
        info[k, 0] = 100 * initial
        info[k, 1] = 100 * value
        info[k, 2] = 100 * gap
        info[k, 3] = it
    return weights, info


def score(x, w, y, tag):
    idx = np.argsort(x, axis=1)
    z = np.take_along_axis(x, idx, axis=1)
    p = np.take_along_axis(w, idx, axis=1)
    c = np.cumsum(p, axis=1)
    val = 100 * (p * (np.abs(z - y[:, None]) - z * (2 * c - p - 1))).sum(1)
    pred = z[np.arange(len(y)), (c < 0.90 - 1.0e-12).sum(1)]
    e = y - pred
    return {
        tag: val,
        tag + "_above90": 100.0 * (e > 0),
        tag + "_loss90": np.maximum(90 * e, -10 * e),
    }


def run(args, t):
    tr, te = [inputs(args, t, k) for k in ("train", "test")]
    prepare(tr)
    prepare(te)
    q = recalibrate(tr, te, "limit")
    a = recalibrate(tr, te, "ramp")
    x = te["x"]
    y = te["y"]
    print(t, len(y), "forecasts", flush=True)
    r = ramp(x)
    w, diag = fit(te["m"], r, q, a)
    assert w.min() >= 0 and np.isfinite(diag).all()
    np.testing.assert_allclose(w.sum(1), 1.0, atol=1.0e-10, rtol=0.0)
    assert (diag[:, 1] <= diag[:, 0] + 1.0e-12).all()
    print(
        t,
        "max gap",
        diag[:, 2].max(),
        "mean gap",
        diag[:, 2].mean(),
        "mean iterations",
        diag[:, 3].mean(),
        flush=True,
    )
    results = score(te["m"], w, te["ymin"], "limit")
    results.update(score(r, w, ramp(y), "ramp"))
    results.update(score(x.max(2), w, y.max(1), "peak"))
    hourly = []
    for i in range(0, len(x), 64):
        z = x[i : i + 64].transpose(0, 2, 1)
        n, h, p = z.shape
        loss = score(
            z.reshape(n * h, p),
            np.repeat(w[i : i + 64], h, axis=0),
            y[i : i + 64].ravel(),
            "hour",
        )
        hourly.append(loss["hour"].reshape(n, h).mean(1))
    results["hour"] = np.concatenate(hourly)
    wt = mass(te)
    interval = weighted(te)
    path = args.work / (t + "_" + args.model + "_joint.npz")
    with np.load(path) as prior:
        joint = {k: prior["joint__" + k] for k in results}
        native = {k: prior["native__" + k] for k in results}
    np.testing.assert_allclose(
        native["limit"],
        score(te["m"], np.full_like(w, 1 / w.shape[1]), te["ymin"], "limit")["limit"],
        atol=1.0e-8,
        rtol=0.0,
    )
    table = []
    for name, v in results.items():
        diff = joint[name] - v
        lo, hi = np.percentile(interval @ diff, [2.5, 97.5])
        table.append(
            dict(
                task=t,
                measure=name,
                n=len(y),
                native=wt @ native[name],
                reweight=wt @ v,
                joint=wt @ joint[name],
                joint_minus_reweight=wt @ diff,
                low=lo,
                high=hi,
            )
        )
    table = pd.DataFrame(table)
    table.to_csv(args.output / (t + "_paired.csv"), index=False)
    print(table.round(5).to_string(index=False), flush=True)
    qd = pd.DataFrame(
        [
            dict(
                task=t,
                n=len(y),
                members=w.shape[1],
                initial=wt @ diag[:, 0],
                fit=wt @ diag[:, 1],
                gap=wt @ diag[:, 2],
                max_gap=diag[:, 2].max(),
                iterations=wt @ diag[:, 3],
                ess=wt @ (1 / (w**2).sum(1)),
                mass_moved=50 * wt @ np.abs(w - 1 / w.shape[1]).sum(1),
            )
        ]
    )
    qd.to_csv(args.output / (t + "_fit.csv"), index=False)
    np.savez_compressed(
        args.work / (t + "_" + args.model + "_reweight.npz"),
        **results,
        diagnostics=diag,
    )


if __name__ == "__main__":
    args = cli()
    args.output.mkdir(parents=True, exist_ok=True)
    assert args.work is not None
    for t in args.tasks:
        run(args, t)
