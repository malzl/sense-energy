"""Projection identity checks, independent t CRPS quadrature, synthetic oracle."""

import numpy as np
import pandas as pd
import torch
from learn import HERE, scheme, synthetic
from pilot import crps, estimators, load, neural, solve
from scipy.integrate import quad
from scipy.special import stdtr


def structure(nets):
    rng = np.random.default_rng(413)
    G = scheme(17, 5, 7).numpy().astype(float)
    q, m = G.shape
    p = q + m
    S = np.vstack([np.eye(m), G])
    A = np.c_[-G, np.eye(q)]
    W = rng.normal(size=(4, p, p))
    W = W @ W.transpose(0, 2, 1) + np.eye(p)
    temp = S.T @ np.linalg.inv(W)
    np.testing.assert_allclose(solve(A, W), S @ np.linalg.solve(temp @ S, temp), atol=1.0e-10)
    E = rng.normal(size=(16, 8, p))
    a = neural(G, E, nets)
    ip = rng.permutation(m)
    iq = rng.permutation(q)
    ix = np.r_[ip, iq + m]
    b = neural(G[iq][:, ip], E[:, :, ix] * 37, nets)
    for before, after in zip(a, b):
        np.testing.assert_allclose(before[:, ix][:, :, ix], after, atol=1.0e-9)
    for df in [3, 20, 43, 78]:
        for z in [0.0, 1.43, 5.0]:
            val = (
                quad(lambda u: stdtr(df, u) ** 2, -np.inf, z)[0]
                + quad(lambda u: stdtr(df, -u) ** 2, z, np.inf)[0]
            )
            np.testing.assert_allclose(crps(z, 1.0, df), val, atol=1.0e-9)
    print("Projection, permutation, rescaling and t CRPS checks passed")


def simulated(nets):
    rows = []
    for m in [12, 48]:
        for n in [4, 8, 32]:
            for kind in ["prior", "independent", "bottom"]:
                G = scheme(m, m // 3, 3).numpy().astype(float)
                q = len(G)
                A = np.c_[-G, np.eye(q)]
                S = np.vstack([np.eye(m), G])
                p = q + m
                b = 256
                # New draws under the training generator and two deliberately shifted priors.
                if kind == "prior":
                    E, L = synthetic(torch.from_numpy(G).float(), n, b)
                    E, L = E.numpy().astype(float), L.numpy().astype(float)
                else:
                    L = np.eye(p) * np.exp(np.clip(np.random.randn(b, 1, p) * 0.7, -2.0, 2.0))
                    if kind == "bottom":
                        L[:, m:, :m] = G @ L[:, :m, :m]
                        L[:, m:, m:] *= 0.5
                    E = np.random.randn(b, n, p) @ L.transpose(0, 2, 1)
                oracle = solve(A, L @ L.transpose(0, 2, 1))
                if kind == "bottom":
                    np.testing.assert_allclose(
                        oracle, np.broadcast_to(S @ np.eye(p)[:m], oracle.shape), atol=1.0e-8
                    )
                opt = ((oracle @ L) ** 2).sum(-1)
                unit = np.sqrt(opt).sum(-1)
                for lab, P, sig, df in estimators(nets, G, E, np.zeros((b, p)), S):
                    if df is not None or lab.startswith("Seed"):
                        continue
                    future = ((P @ L) ** 2).sum(-1)
                    assert np.all(future >= opt - 1.0e-7)
                    est = ((P @ E.transpose(0, 2, 1)) ** 2).mean(-1)
                    expected = (np.sqrt(2 * (future + est)) - np.sqrt(est)).sum(-1)
                    rows.append(
                        dict(
                            mode=kind,
                            nodes=p,
                            history=n,
                            method=lab,
                            excess_crps=100 * (expected / unit - 1).mean(),
                            location_only=100 * ((future**0.5).sum(-1) / unit - 1).mean(),
                        )
                    )
    d = pd.DataFrame(rows)
    d.to_csv(HERE / "oracle.csv", index=False, float_format="%.7f")
    print(d.groupby(["mode", "method"]).excess_crps.mean().unstack().round(3).to_string())


if __name__ == "__main__":
    torch.manual_seed(1431)
    torch.set_num_threads(2)
    np.random.seed(102)
    nets = load()
    structure(nets)
    simulated(nets)
