"""Independent checks for the fixed-grid bounds and minimax path updates."""

from pathlib import Path

import numpy as np
import pandas as pd
from experiment import bound
from scipy.optimize import linprog

HERE = Path(__file__).parent


def test_bounds():
    rng = np.random.default_rng(413)
    for n in [2, 3, 7, 16, 48, 96]:
        D = np.diff(np.eye(n), axis=0)
        A = np.c_[np.r_[D, -D], -np.ones(2 * n - 2)]
        for k in range(20):
            lo = rng.standard_normal(n)
            hi = lo + rng.uniform(size=n) * (0.2 if k <= 10 else 4)
            lower, upper, r = bound(lo, hi)
            ans = linprog(
                np.r_[np.zeros(n), 1],
                A,
                np.zeros(len(A)),
                bounds=list(zip(lo, hi)) + [(0, None)],
                method="highs",
            )
            assert ans.success
            np.testing.assert_allclose(ans.fun, r, atol=1.0e-10)
            dist = np.abs(np.arange(n)[:, None] - np.arange(n))
            np.testing.assert_allclose((lo - r * dist).max(1), lower, atol=1.0e-10)
            np.testing.assert_allclose((hi + r * dist).min(1), upper, atol=1.0e-10)
            zero = np.clip(np.zeros(n), lower, upper)
            assert np.all(np.abs(zero) <= np.abs(ans.x[:-1]) + 1e-10)
    print("120 minimax updates verified by linear programming")


def fold(y):
    return 1 - np.abs(y % 2 - 1)


def check_grid():
    total = 0
    for m in [2, 3, 5, 7, 8, 11, 16, 31, 32, 63]:
        mid = (np.arange(m) + 0.5) / m
        for n in [4, 5, 8, 16, 24, 32, 48, 96, 288, 1024]:
            h = n / m
            nearest = int(round(1 / h))
            if nearest > 0:
                x = fold((2 * np.arange(m)[:, None] + 0.5 + np.arange(n + 1) * nearest) / m)
                np.testing.assert_allclose(
                    np.sort(x, axis=0), np.broadcast_to(mid[:, None], x.shape), atol=1e-10
                )
                np.testing.assert_allclose(
                    np.max(np.abs(np.diff(x)), axis=1) * n, h * nearest, atol=1.0e-10
                )
                total += 1
            if n >= m:
                for rho in [0.0, 0.1, 0.2, 0.3, 0.4, 0.45, 0.48, 0.49, 0.5]:
                    k = int(np.floor(1 / max(1 - 2 * rho, 1 / h)))
                    x = fold((2 * np.arange(m)[:, None] + (0.5 + np.arange(n + 1)) / k) / m)
                    assert np.abs(np.sort(x, axis=0) - mid[:, None]).max() <= rho / m + 1.0e-10
                    np.testing.assert_allclose(
                        np.max(np.abs(np.diff(x)), axis=1) * n, h / k, atol=1.0e-10
                    )
                    total += 1
    print(total, "phase grids and rates checked")


def comparisons():
    for src, ref in [("public", "public"), ("sense", "nhs"), ("sense_weather", "nhs_weather")]:
        df = pd.read_csv(HERE / (src + "_scores.csv"))
        df = df[
            (df.ref == "native")
            & df.method.isin(["native", "pairs", "rank", "filter", "interval", "relax_rank"])
        ]
        df["method"] = df.method.replace({"interval": "relax"})
        d0 = pd.read_csv(HERE.parent / (ref + "_intervals_scores.csv"))
        m = df.merge(
            d0, on=["method", "ref", "metric", "cases", "groups", "units"], validate="one_to_one"
        )
        assert len(m) == len(df) == 36
        for f in ["gain", "low", "high", "wins"]:
            np.testing.assert_allclose(m[f + "_x"], m[f + "_y"], atol=1.0e-7)
    print("108 previous score contrasts and paired intervals reproduced")


if __name__ == "__main__":
    test_bounds()
    check_grid()
    comparisons()
