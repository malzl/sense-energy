"""Exact population minimiser for a Gaussian template and Gaussian marginals.
No forecast outcomes are required. The chain has two distinct endpoints.
"""

from pathlib import Path

import numpy as np
import pandas as pd
from scipy.linalg import cho_solve

ROOT = Path(__file__).parent


def optimal(V, target, lam):
    T = len(target)
    D = np.diff(np.eye(T), axis=0)
    M = np.eye(T) + lam * (D.T @ D)
    np.linalg.cholesky(V)
    assert np.min(target) > 0 and lam >= 0

    def state(z):
        W = M + np.diag(z)
        R = cho_solve((np.linalg.cholesky(W), True), np.eye(T))
        A = R @ M
        K = A @ V @ A.T
        # tr(M V M R) = tr(M V) - tr(V M R diag(z)).
        # Subtract the constant before accumulating to avoid cancellation.
        cost = (target - np.diag(A @ V)) @ z
        return cost, R, A, K

    z = np.zeros(T)
    for it in range(120):
        val, R, A, K = state(z)
        grad = target - np.diag(K)
        if np.max(np.abs(grad) / target) < 1.0e-8:
            break
        step = np.linalg.solve(2 * (R * K), -grad)
        step_size = 1.0
        for _ in range(65):
            next_z = z + step_size * step
            try:
                new, Rnew, Anew, Knew = state(next_z)
                if new <= val + 1.0e-4 * step_size * grad @ step + 1e-13 * abs(val) or (
                    np.linalg.norm(grad) < 1e-4
                    and np.linalg.norm(target - np.diag(Knew)) < 0.5 * np.linalg.norm(grad)
                ):
                    z = next_z
                    break
            except np.linalg.LinAlgError:
                pass
            step_size *= 0.5
        else:
            raise ArithmeticError("line search failed")
    else:
        raise ArithmeticError("solver did not converge")
    np.testing.assert_allclose(np.diag(K), target, rtol=2.0e-8)
    E = A - np.eye(T)
    J = np.trace(M @ E @ V @ E.T)
    lower = -val
    np.testing.assert_allclose(J, lower, rtol=2.0e-6, atol=2.0e-6)
    return A, K, J, z


def probe():
    rng = np.random.default_rng(591)
    rows = []
    for T in (2, 8, 24, 48, 96):
        D = np.diff(np.eye(T), axis=0)
        e = rng.normal(size=(32000, T))
        l = rng.normal(size=(len(e), 1))
        for b in (1.0, 0.95, 0.90, 0.8, 0.50):
            var = b ** (-2) - 1
            V = np.eye(T) + var
            X = e + l * np.sqrt(var)
            m0 = np.abs(np.diff(X, axis=1)).max(-1)
            for lam in (0.0, 1.0, 4.0, 16.0, 64.0, 256.0, 1024.0, 4096.0):
                A, K, J, z = optimal(V, np.ones(T), lam)
                if lam == 0:
                    np.testing.assert_allclose(A, b * np.eye(T), atol=1.0e-8)
                Y = X @ A.T
                m = np.abs(np.diff(Y, axis=1)).max(-1)
                # Independent copies: U-statistics excluding equal row indices.
                N = len(m)

                def expectation(u, v):
                    from growth import mean_abs

                    return (N * mean_abs(u, v) - np.mean(np.abs(u - v))) / (N - 1)

                native = 0.5 * expectation(m0, m0)
                risk = expectation(m0, m) - 0.5 * expectation(m, m)
                avg_sd = np.mean(np.sqrt(np.diag(D @ K @ D.T) / 2))
                rows.append(
                    dict(
                        T=T,
                        b=b,
                        lam=lam,
                        cost=J,
                        increment_sd_ratio=avg_sd,
                        ramp_loss_pct=100 * (risk / native - 1),
                    )
                )
    df = pd.DataFrame(rows)
    df.to_csv(ROOT / "population.csv", index=False, float_format="%.10g")
    print(df.query("T==48 and b==.9").round(5).to_string(index=False), flush=True)


def check():
    rng = np.random.default_rng(129)
    for T in (2, 7, 24, 48):
        for _ in range(8):
            f = rng.normal(size=(T, T))
            V = f @ f.T / T + np.eye(T)
            scale = np.exp(0.35 * rng.normal(size=T))
            A, K, J, z = optimal(V, scale**2, 4.0)
            ordinary = np.diag(scale / np.sqrt(np.diag(V))) - np.eye(T)
            D = np.diff(np.eye(T), axis=0)
            assert J <= np.trace((np.eye(T) + 4 * D.T @ D) @ ordinary @ V @ ordinary.T) + 1e-6
        for lam in (1.0, 4.0, 16.0):
            G = np.linalg.inv(np.eye(T) + lam * (D.T @ D))
            ratio = 1 - 0.5 * np.diag(G, 1) * (1 / np.diag(G)[:-1] + 1 / np.diag(G)[1:])
            a = 0.0001
            A, K, J, z = optimal(np.eye(T) + a, np.ones(T), lam)
            np.testing.assert_allclose(
                (1 - np.sqrt(np.diag(D @ K @ D.T) * 0.5)) / (1 - (1 + a) ** (-0.5)),
                ratio,
                atol=0.0005,
            )
    print("All checks passed", flush=True)


if __name__ == "__main__":
    check()
    probe()
