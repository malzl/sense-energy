"""Exact expected loss on the Gaussian rotation and the reflected uniform process."""

from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd
from grid_theory.gaussian import calculate
from operations import HERE
from scipy.special import erf, ndtr, ndtri


def half(a):
    m = a.shape[1]
    return np.einsum("ij...,j->i...", np.sort(a, axis=1), (2 * np.arange(m) + 1 - m) / m**2)


def test(n, m):
    total = 320
    a, b = np.random.default_rng(m + 706).normal(size=(2, total, m))
    x = a[..., None] * np.cos(np.linspace(0, np.pi, n + 1)) + b[..., None] * np.sin(
        np.linspace(0, np.pi, n + 1)
    )
    u, w = np.polynomial.legendre.leggauss(48)
    s = 2 * n * np.sin(np.pi / (2 * n)) * np.cos(u * np.pi / (2 * n))
    c = s * np.sqrt(np.pi / 2)
    w *= 0.5

    def loss(rate):
        return (rate + c @ w - 2 * (erf(rate[:, :, None] / (s * np.sqrt(2))) @ (w * c))).mean(
            1
        ) - half(rate)

    j = np.arange(1, m + 1)

    def grid(p):
        return np.broadcast_to(ndtri(p)[None, :, None], x.shape)

    mid = grid((j - 0.5) / m)
    # Finite caps for the two outer intervals leave one admissible point in each bin.
    edge = ndtri(np.clip(np.arange(m + 1) / m, 1e-10, 1 - 1.0e-10))
    from combine_paths import assign, exact
    from grid_theory.experiment import minimax
    from intervals import relax

    lo = np.broadcast_to(edge[:-1][None, :, None], x.shape)
    hi = np.broadcast_to(edge[1:][None, :, None], x.shape)
    rank = assign(x, mid)
    one = relax(x, rank, lo, hi)
    y = minimax(x, one, lo, hi)[0]
    paths = dict(
        native=x,
        rank=rank,
        ecc=assign(x, grid(j / (m + 1))),
        column=exact(x, mid),
        constant=mid,
        interval=one,
        proposed=y,
        restore=assign(y, mid),
        direct=minimax(x, x, lo, hi)[0],
    )
    bayes, lower, _, pct = calculate(n, m, 64)
    rows = []
    for key, v in paths.items():
        rate = np.abs(np.diff(v, axis=-1)).max(-1) * n
        err = loss(rate) - bayes
        if key in ["rank", "column", "constant", "restore"]:
            assert np.min(err) > lower - 1.0e-8
        level = (
            (v * (2 * ndtr(v) - 1) + np.sqrt(2 / np.pi) * np.exp(-0.5 * v * v)).mean(1)
            - half(v)
            - 1 / np.sqrt(np.pi)
        )
        disp = abs(v[:, :, -1] - v[:, :, 0])
        # Endpoint displacement equals twice a standard half-normal.
        e_disp = np.mean(
            disp
            + 2 * np.sqrt(2 / np.pi)
            - 2
            * (
                disp * 2 * ndtr(-disp / 2) + 2 * np.sqrt(2 / np.pi) * (1 - np.exp(-disp * disp / 8))
            ),
            axis=1,
        )
        e_disp -= half(disp) + 2 * np.sqrt(2 / np.pi) * (np.sqrt(2) - 1)
        assert np.min(e_disp) > -1e-8 and np.min(level) > -1e-8 and np.min(err) > -1e-8
        rows.append(
            dict(
                N=n,
                m=m,
                method=key,
                rate=100 * err.mean() / bayes,
                se=100 * err.std(ddof=1) / np.sqrt(total) / bayes,
                bound=pct,
                level=100 * level.mean() * np.sqrt(np.pi),
                displacement=100 * e_disp.mean() / (2 * np.sqrt(2 / np.pi) * (np.sqrt(2) - 1)),
            )
        )
    return rows


def folded(u):
    return 1 - np.abs(u % 2 - 1)


def triangle():
    total = 0
    for m in (9, 10, 16, 19, 32, 50, 128):
        for n in (3, 4, 10, 15, 20, 47, 80, 144, 499, 1000):
            p = (2 * np.arange(m) + 0.5) / m
            grid = np.arange(n + 1)
            raw = folded(p[:, None] + grid / n)
            rank = np.sort(raw, axis=0)
            lo = np.arange(m)[:, None] / m
            assert np.all(rank >= lo - 1e-10) and np.all(rank <= lo + 1 / m + 1e-10)
            np.testing.assert_allclose(np.max(np.abs(np.diff(raw)), axis=1) * n, 1)
            k = round(m / n)
            snapped = folded(p[:, None] + grid * k / m)
            np.testing.assert_allclose(
                np.sort(snapped, axis=0), np.broadcast_to(lo + 0.5 / m, rank.shape)
            )
            if k > 0:
                np.testing.assert_allclose(n * np.max(np.abs(np.diff(snapped)), axis=1), k * n / m)
            s = 1 - 4 / m
            u = (2 * np.arange(m - 4) + 0.5) / (m - 4)
            middle = 2 / m + s * folded(u[:, None] + grid / (n * s))
            tails = np.broadcast_to(np.array([0.5, 1.5, m - 1.5, m - 0.5])[:, None] / m, (4, n + 1))
            z = np.sort(np.vstack([tails, middle]), axis=0)
            from bands import roots

            a, b = roots(m)
            assert np.all(z >= a[:, None] - 1e-12) and np.all(z <= b[:, None] + 1.0e-12)
            np.testing.assert_allclose(n * np.max(np.abs(np.diff(middle)), axis=1), 1)
            total += 1
    print("Verified", total, "triangle grids")


if __name__ == "__main__":
    triangle()
    with ThreadPoolExecutor(max_workers=5) as pool:
        a = pd.DataFrame(
            [
                r
                for rows in pool.map(
                    lambda z: test(*z),
                    [(n, m) for n in [4, 8, 16, 24, 48, 96, 144, 288] for m in [8, 16, 32]],
                )
                for r in rows
            ]
        )
    a.to_csv(HERE / "controlled.csv", index=False, float_format="%.10g")
    print(a.query("m==16").pivot(index="N", columns="method", values="rate").round(1))
