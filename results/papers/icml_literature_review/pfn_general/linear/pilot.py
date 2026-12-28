"""Evaluate the frozen neural reconciler and reference rules with Gaussian marginal CRPS."""

import time

import numpy as np
import pandas as pd
import torch
from datasets import public, sense
from learn import HERE, SEEDS, Net
from scipy.special import beta, gammaln, ndtr, stdtr, stdtrit


def crps(error, scale, df=None):
    """Gaussian or t CRPS. The latter uses scale, not standard deviation."""
    scale = np.maximum(1e-20, scale)
    z = error / scale
    if df is None:
        return error * (2 * ndtr(z) - 1) + scale * (
            np.sqrt(2 / np.pi) * np.exp(-0.5 * z * z) - 1 / np.sqrt(np.pi)
        )
    c = 2 * np.sqrt(df) / (df - 1) * beta(0.5, df - 0.5) / beta(0.5, 0.5 * df) ** 2
    pdf = np.exp(
        gammaln(0.5 * (df + 1))
        - gammaln(0.5 * df)
        - 0.5 * np.log(df * np.pi)
        - 0.5 * (df + 1) * np.log1p(z * z / df)
    )
    return error * (2 * stdtr(df, z) - 1) + scale * (2 * pdf * (df + z * z) / (df - 1) - c)


def solve(A, W):
    """I-W A'(AWA')^-1 A, implemented via a linear solve."""
    AW = A @ W
    return np.eye(A.shape[1]) - np.linalg.solve(AW @ A.T, AW).swapaxes(-1, -2) @ A


def shrink(E):
    n = E.shape[1]
    Z = E - E.mean(1, keepdims=True)
    cov = Z.transpose(0, 2, 1) @ Z / n
    std = Z / (Z.std(1, keepdims=True) + 1e-10)
    r = std.transpose(0, 2, 1) @ std / n
    q = std**2
    v = (q.transpose(0, 2, 1) @ q / n - r**2) / (n - 1)

    def off(d):
        return d.sum((1, 2)) - d.trace(axis1=1, axis2=2)

    a = np.clip(off(v) / np.maximum(off(r**2), 1e-10), 0, 1)
    mix = (1 - a[:, None, None]) * cov
    i = np.arange(E.shape[-1])
    mix[:, i, i] = np.diagonal(cov, axis1=1, axis2=2)
    return mix


def load():
    models = []
    for seed in SEEDS:
        net = Net()
        net.load_state_dict(
            torch.load(HERE / f"model_{seed}.pt", map_location="cpu", weights_only=True)
        )
        models.append(net.eval().double())
    return models


@torch.inference_mode()
def neural(G, E, nets):
    return [net(torch.from_numpy(G), torch.from_numpy(E)).numpy() for net in nets]


def estimators(nets, G, E, f, full):
    q, m = G.shape
    b, n, p = E.shape
    A = np.c_[-G, np.eye(q)]
    S = np.vstack([np.eye(m), G])
    I = np.eye(p)
    BU = S @ I[:m]
    W = E.transpose(0, 2, 1) @ E / n
    # Mean squared errors have been normalised to unit scale by batch().
    floor = 1.0e-6 * I
    D = I * W + floor
    yield "Bottom up", BU, None, None
    yield "OLS", solve(A, I), None, None
    yield "Variance", solve(A, D), None, None
    M = solve(A, shrink(E) + floor)
    yield "MinT shrink", M, None, None
    yield "Half MinT", 0.5 * BU + 0.5 * M, None, None
    for k in (0.25, 4, 32):
        Psi = n * W + k * D
        P = solve(A, Psi)
        yield "Ridge " + str(k), P, None, None
        if k == 4:
            # Empirical Bayes. IW(p+1+k,kD), conditional on D fixed.
            # The conditional multivariate t has n+k+2+q degrees of freedom.
            d = f @ A.T
            a = np.linalg.solve(A @ Psi @ A.T, d[:, :, None])[:, :, 0]
            deg = n + k + 2 + q
            factor = (1 + (d * a).sum(1)) / deg
            # Map covariance of reconciled leaves to all desired quantities.
            V = P[:, :m, :] @ Psi @ P[:, :m, :].transpose(0, 2, 1)
            var = ((full @ V) * full).sum(-1)
            yield "Bayes t", P, np.sqrt(np.maximum(0, var) * factor[:, None]), deg
    Ps = neural(G, E, nets)
    for seed, P in zip(SEEDS, Ps):
        yield "Seed " + str(seed), P, None, None
    yield "Prior", sum(Ps) / len(Ps), None, None


def batch(nets, GG, F, Y, n, missing):
    # All rows are measured at evaluation. Retrospective observations
    # are used only through the specified earlier errors and common normalisation.
    q, m = GG.shape
    allS = np.vstack([np.eye(m), GG])
    keep = np.arange(q)
    if missing:
        keep = keep[::2]
        keep = keep[keep != q - 1]
    G = GG[keep]
    S = np.vstack([np.eye(m), G])
    keepall = np.r_[np.arange(m), keep + m]
    obs = Y[:, -n - 1 : -1] @ S.T
    his = F[:, -n - 1 : -1, keepall]
    scale = np.sqrt(np.mean((his - obs) ** 2, axis=(1, 2))).clip(min=1e-8)
    E = (his - obs) / scale[:, None, None]
    f = F[:, -1, keepall] / scale[:, None]
    truth = Y[:, -1] @ allS.T / scale[:, None]
    # Compare identical spreads around each forecast centre as a secondary analysis.
    basewidth = np.sqrt(np.mean((E[:, :, :m] @ allS.T) ** 2, 1))
    seen = np.ones(len(allS), bool)
    seen[keepall] = False
    outputs = []
    for label, P, sig, df in estimators(nets, G, E, f, allS):
        # Check the projection on every hierarchy including missing inputs.
        assert np.max(abs(P @ S - S)) < 1e-6
        assert np.max(abs(S @ P[..., :m, :] - P)) < 1e-6
        B = allS @ P[..., :m, :]
        point = (B @ f[:, :, None])[:, :, 0]
        if sig is None:
            sig = np.sqrt(np.mean((B @ E.transpose(0, 2, 1)) ** 2, -1))
        err = point - truth
        loss = crps(err, sig, df) * scale[:, None]
        common = crps(err, basewidth) * scale[:, None]
        assert np.isfinite(loss).all()

        def aggregate(x):
            return x.sum(1) / allS[:, 0].sum()

        dd = dict(
            crps=aggregate(loss),
            fixed=aggregate(common),
            mae=aggregate(abs(err) * scale[:, None]),
            total=loss[:, -1],
            leaves=loss[:, :m].sum(1),
            coverage=(
                abs(err) <= sig * (1.2815515655446004 if df is None else stdtrit(df, 0.9))
            ).mean(1),
        )
        if missing:
            dd["withheld"] = loss[:, seen].sum(1)
        outputs.append((label, dd))
    return outputs


def run(nets):
    rows = []
    for fn in (public, sense):
        for name, group, G, F, Y, days in fn():
            q, m = G.shape
            assert np.isfinite(F).all() and np.isfinite(Y).all()
            assert np.all(G.sum(0) == G[:, 0].sum()) and np.all(G[-1] == 1)
            assert np.all(np.diff(days.astype("int64")) > 0)
            for n in (4, 8, 32):
                if n >= F.shape[1]:
                    continue
                for missing in (False, True):
                    for method, d in batch(nets, G, F, Y, n, missing):
                        frame = pd.DataFrame(d)
                        frame["day"] = days
                        frame["unit"] = group
                        frame["task"] = name
                        frame["n"] = n
                        frame["missing"] = missing
                        frame["nodes"] = q + m
                        frame["constraints"] = q
                        frame["method"] = method
                        rows.append(frame)
            print("finished", name, len(days), m + q, flush=True)
    return pd.concat(rows, ignore_index=True)


def summarize(z):
    columns = ["crps", "mae", "fixed", "total", "leaves", "coverage", "withheld"]
    units = z.groupby(["task", "unit", "missing", "n", "method"])[columns].mean()
    results = []
    for (name, miss, n), r in z.groupby(["task", "missing", "n"]):
        panel = units.loc[name].xs((miss, n), level=("missing", "n"))
        for loss in columns:
            if not miss and loss == "withheld":
                continue
            val = panel[loss].unstack()
            assert (val > 0).all().all()
            bu = val["Bottom up"]
            for method in val:
                results.append(
                    dict(
                        task=name,
                        missing=miss,
                        history=n,
                        metric=loss,
                        method=method,
                        units=len(val),
                        cases=len(r[r.method == method]),
                        nodes_min=r.nodes.min(),
                        nodes_max=r.nodes.max(),
                        constraints_min=r.constraints.min(),
                        constraints_max=r.constraints.max(),
                        relative=100 * np.exp(np.log(val[method] / bu).mean()),
                        level_mean=val[method].mean(),
                        wins_vs_BU=(val[method] < bu).sum(),
                    )
                )
    rr = pd.DataFrame(results)
    rr.to_csv(HERE / "scores.csv", index=False, float_format="%.8f")
    print(
        rr.query("history==8 and metric=='crps'")
        .pivot(index=["task", "missing"], columns="method", values="relative")
        .round(3)
        .to_string()
    )
    return rr


if __name__ == "__main__":
    start = time.monotonic()
    torch.set_num_threads(2)
    nets = load()
    z = run(nets)
    summarize(z)
    from uncertainty import estimates

    estimates(z)
    print("Elapsed seconds", round(time.monotonic() - start, 1))
