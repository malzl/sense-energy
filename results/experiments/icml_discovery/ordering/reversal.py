"""Exact expected score gaps for two laws with identical one-dimensional marginals.
Exhaustive enumeration provides an independent check at small horizons."""

from itertools import product
from pathlib import Path
import math
import numpy as np
from scipy.stats import binom
from scipy.spatial.distance import cdist
import pandas as pd

ROOT = Path(__file__).parent
A = 0.75


def exact(T):
    n = T - 8
    assert n >= 2
    p = binom.pmf(np.arange(n + 1), n, 0.5).astype(np.longdouble)

    def f(j):
        return np.sqrt((A * A * np.arange(n + 1, dtype=np.longdouble) + j) / T)

    wrong = (p @ (-f(0) + 3 * f(1) - 3 * f(2) + f(3))) / 4
    q = binom.pmf(np.arange(n - 1), n - 2, 0.5).astype(np.longdouble)

    def g(b):
        u = (np.arange(n - 1, dtype=np.longdouble) + b) * A * A
        return 0.25 * np.sqrt(u / T) + 0.75 * np.sqrt((u + 2) / T)

    right = (q @ (2 * g(1) - g(0) - g(2))) / 8
    return np.array(
        [
            [wrong, 0.0, (1 - A) / 16, (1 - A) / 16, 1 / 8],
            [right, A * A / (4 * math.comb(T, 2)), 0.0, 0.0, 0.0],
        ],
        float,
    )


def laws(T):
    for choice in range(3):
        paths = []
        for u, v in product((0, 1), repeat=2):
            for d in product((0, A), repeat=T - 8):
                if choice == 2 and d[0] != d[1]:
                    continue
                paths.append([0, u, 0, v, 0, (u + v + int(choice == 1)) % 2, 0, A, *d])
        yield np.array(paths)


def brute(T):
    truth, Q, R = laws(T)

    def regret(x, y):
        return (cdist(x, y).mean() - 0.5 * cdist(y, y).mean() - 0.5 * cdist(x, x).mean()) / np.sqrt(
            T
        )

    def var(x):
        i, j = np.triu_indices(T, 1)
        return abs(x[:, i] - x[:, j]).mean(0)

    def f(x):
        return [x.max(1), abs(np.diff(x, axis=1)).max(1)]

    out = []
    for b in (Q, R):
        np.testing.assert_array_equal(b.mean(0), truth.mean(0))
        v = [regret(truth, b), np.mean((var(truth) - var(b)) ** 2)]
        for m, z in zip(f(truth), f(b)):
            v.append((1 - A) * ((m == 1).mean() - (z == 1).mean()) ** 2)
        action = (f(b)[0] == 1).mean() > 7.0 / 8
        cost = 7.0 / 8 if action else (f(truth)[0] == 1).mean()
        out.append(v + [cost - 0.75])
    return np.array(out)


if __name__ == "__main__":
    data = []
    for T in (10, 11, 12, 16, 24, 48, 96, 192, 288, 384, 768, 1536, 3072):
        a = exact(T)
        if T <= 12:
            np.testing.assert_allclose(a, brute(T), rtol=0, atol=2e-15)
        assert np.all(a >= 0)
        data.append([T, *a.ravel()])
    metrics = ["energy", "variogram", "peak_CRPS", "ramp_CRPS", "decision_regret"]
    df = pd.DataFrame(data, columns=["T"] + [law + "_" + m for law in ("Q", "R") for m in metrics])
    df.to_csv(ROOT / "ordering.csv", index=False)
    print(
        df[["T", "Q_energy", "R_energy", "Q_peak_CRPS", "Q_decision_regret"]].to_string(index=False)
    )
