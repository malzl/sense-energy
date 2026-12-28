"""Finite sample lower bound for the sinusoidal Gaussian example by quadrature."""

from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import erf


def calculate(N, m, nodes):
    u, w = np.polynomial.legendre.leggauss(nodes)
    w *= 0.5
    scale = 2 * N * np.sin(np.pi / (2 * N)) * np.cos(u * np.pi / (2 * N))
    joint = (1 / scale[:, None] ** 2 + 1 / scale[None, :] ** 2) ** (-0.5)
    c = np.sqrt(np.pi / 2.0)
    bayes = c * (w @ scale - w @ joint @ w)
    constant = c * w @ joint @ w
    H = np.sqrt(2 * np.pi) * N / m
    trunc = lambda z: c * z * erf(H / (z * np.sqrt(2.0)))
    lower = w @ trunc(joint) @ w - (w @ trunc(scale)) ** 2 / H
    assert 0 < lower <= constant
    return np.array([bayes, lower, constant, 100 * lower / bayes])


if __name__ == "__main__":
    rows = []
    for N in [2, 8, 24, 47, 48, 95, 96, 288, 1024, 65536]:
        for m in [8, 16, 28, 32, 64]:
            a = calculate(N, m, 32)
            np.testing.assert_allclose(a, calculate(N, m, 64), atol=1.0e-10, rtol=1.0e-10)
            rows.append([N, m, *a])
    out = pd.DataFrame(
        rows, columns=["N", "m", "bayes", "lower", "constant_excess", "relative_lower_pct"]
    )
    out.to_csv(Path(__file__).with_suffix(".csv"), index=False, float_format="%.10g")
    print(out[out.m == 16].round(5).to_string(index=False))
