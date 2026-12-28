"""Population CRPS and finite-ensemble tests with correct conditional distributions."""

from pathlib import Path

import numpy as np
import pandas as pd
from combine_paths import assign
from evaluate import algorithms, summary
from optimality.certificate import pairwise
from scipy.integrate import quad
from scipy.special import ndtr, ndtri

ROOT = Path(__file__).parent


def conditional(m0, V, m1, s2):
    # Reconstruct the Gaussian posterior given one informative scalar update.
    shrink = np.diag(V) - s2
    assert np.min(shrink) >= -1e-10
    v = np.sqrt(shrink.clip(min=0)) * np.sign(m1 - m0)
    assert np.allclose(v * v, shrink)
    if (v != 0).any():
        z = (m1 - m0)[v != 0] / v[v != 0]
        np.testing.assert_allclose(z, z[0])
    else:
        z = np.zeros(1)
    np.testing.assert_allclose(m1 - m0, z[0] * v)
    B = V - np.outer(v, v)
    assert np.min(np.linalg.eigvalsh(B)) >= -1.0e-9
    return B


def check():
    rng = np.random.default_rng(413)
    for t in (2, 4, 8, 24, 48):
        for i in range(50):
            v = rng.normal(size=t)
            F = rng.normal(size=(t, t))
            K = F @ F.T / t + np.eye(t) * 0.05
            a = rng.normal(size=t)
            b = a + v * rng.normal()
            V = K + np.outer(v, v)
            np.testing.assert_allclose(conditional(a, V, b, np.diag(K)), K, atol=1.0e-10)
            w = np.linalg.solve(V, v)
            c = v @ w
            A = np.eye(t) - np.outer(v, w) / (1 + np.sqrt(1 - c))
            np.testing.assert_allclose(A @ V @ A.T, K, atol=1.0e-10)
    rows = []
    for b in [1.0, 0.95, 0.90, 0.8, 0.75, 0.6, 0.5, 0.4, 0.25, 0.1, 0.05, 0.01]:
        best = np.sqrt(2 / np.pi) * (np.sqrt(2) - 1)
        excess = np.sqrt(2 / np.pi) * (2 * np.sqrt(1 + b * b) - np.sqrt(2) * (1 + b))
        # Quadrature independent of the closed form.
        integral = quad(lambda u: 4 * (ndtr(u / b) - ndtr(u)) ** 2, 0, np.inf, epsabs=1.0e-12)[0]
        np.testing.assert_allclose(excess, integral, atol=1.0e-11)
        rows.append(
            dict(
                scale=b,
                step_gain=100 * (1 - b),
                ramp_loss=100 * excess / best,
                nominal_80_coverage=100 * (2 * ndtr(ndtri(0.9) * b) - 1),
            )
        )
    pd.DataFrame(rows).to_csv(ROOT / "analytic.csv", index=False, float_format="%.8f")
    print("250 covariance updates and CRPS integrals verified", flush=True)


def simulate():
    # Normal residual standard deviation one. Common signal is known at issue time.
    # By location equivariance the conditional mean can be set to zero.
    rng = np.random.default_rng(583)
    rows = []
    B = 640
    for T in (2, 24, 48):
        for n in (16, 64):
            for shrink in (1.0, 0.8, 0.5, 0.25):
                std = np.sqrt(shrink ** (-2) - 1)
                e = rng.normal(size=(B, n, T))
                x = e + std * rng.normal(size=(B, n, 1))
                q = np.broadcast_to(ndtri((np.arange(n) + 0.5) / n)[None, :, None], x.shape)
                y = rng.normal(size=(B, T))
                p = algorithms(x, q, extended=False)
                p["pairs"] = pairwise(x, p["penalty"], lam=4, sweeps=2)
                # With a common level update, known Gaussian transport shrinks only the row mean.
                true = x - x.mean(-1, keepdims=True) * (1 - 1 / np.sqrt(1 + T * std**2))
                np.testing.assert_allclose(
                    np.diff(true, axis=-1), np.diff(x, axis=-1), atol=1.0e-12
                )
                p.update(
                    native=x, oracle=true, oracle_ranks=assign(true, q), population_rank=shrink * x
                )
                base = summary(x, y)
                for k, v in p.items():
                    a = summary(v, y)
                    ratio = np.mean(np.abs(np.diff(v, axis=-1)).max(-1)) / np.mean(
                        np.abs(np.diff(x, axis=-1)).max(-1)
                    )
                    for metric in ["step", "ramp", "increment"]:
                        ref = base[metric]
                        val = a[metric]
                        rows.append(
                            dict(
                                horizon=T,
                                n=n,
                                b=shrink,
                                method=k,
                                metric=metric,
                                ratio_of_means=ratio,
                                gain=100 * (1 - val.mean() / ref.mean()),
                                difference=(val - ref).mean(),
                                se=np.std(val - ref, ddof=1) / np.sqrt(B),
                            )
                        )
            print(T, n, flush=True)
    pd.DataFrame(rows).to_csv(ROOT / "controlled.csv", index=False, float_format="%.9g")


if __name__ == "__main__":
    check()
    simulate()
