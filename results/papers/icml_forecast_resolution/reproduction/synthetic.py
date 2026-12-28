"""Reproduce the plotted Gaussian example and the level update in Appendix I."""

from pathlib import Path

import numpy as np
import pandas as pd
from interval_assignment import from_grid
from scipy.special import erf, ndtri

DATA = Path(__file__).resolve().parents[1] / "analysis"


def gaussian():
    df = pd.read_csv(DATA / "controlled.csv").query("m==16")
    m = 16
    a, b = np.random.default_rng(m + 706).normal(size=(2, 320, m))

    def states(n, nodes):
        u, w = np.polynomial.legendre.leggauss(nodes)
        t = np.pi / (2 * n)
        return 2 * n * np.sin(t) * np.cos(u * t), w / 2

    for n, g in df.groupby("N"):
        ref = g.set_index("method")
        step = np.linspace(0, np.pi, n + 1)
        x = a[..., None] * np.cos(step) + b[..., None] * np.sin(step)

        def marginal(p):
            return np.broadcast_to(ndtri(p)[None, :, None], (len(x), len(p), n + 1))

        mid = marginal((np.arange(m) + 0.5) / m)
        edges = marginal(np.clip(np.arange(m + 1) / m, 1e-10, 1 - 1.0e-10))
        rank = np.take_along_axis(mid, x.argsort(1, kind="stable").argsort(1), axis=1)
        y = from_grid(x, mid, edges)
        H = n * np.sqrt(2 * np.pi) / m
        c = np.sqrt(np.pi / 2)

        def integral(a, s):
            return c * s * erf(a / (np.sqrt(2) * s))

        for nodes in [32, 64]:
            s, w = states(n, nodes)
            joint = np.hypot(1 / s[:, None], 1 / s) ** (-1)
            optimum = c * (w @ s - w @ joint @ w)
            lower = w @ integral(H, joint) @ w - (w @ integral(H, s)) ** 2 / H
            np.testing.assert_allclose(
                100 * lower / optimum, ref.loc["native", "bound"], atol=1.0e-7
            )
        s, w = states(n, 48)
        for key, z in [("native", x), ("rank", rank), ("proposed", y)]:
            v = n * np.abs(np.diff(z, axis=-1)).max(-1)
            abs_error = v + c * (w @ s) - 2 * integral(v[..., None], s) @ w
            spread = np.abs(v[:, :, None] - v[:, None, :]).mean((1, 2)) / 2
            loss = np.mean(abs_error.mean(1) - spread)
            np.testing.assert_allclose(
                100 * (loss / optimum - 1), ref.loc[key, "rate"], atol=1.0e-7
            )
        print("Gaussian forecast checked at", n, "intervals")


def update():
    df = pd.read_csv(DATA / "growth.csv").query("mode=='fixed_10'").set_index("T")

    def score(x):
        # Mean absolute differences, excluding identical indices.
        n = len(x)
        s = np.sort(x)
        true = (s @ (2 * np.arange(n) + 1 - n)) / (n * (n - 1))
        a = 0.9 * x
        k = np.searchsorted(s, a)
        total = (2 * k - n) * a + s.sum() - 2 * np.r_[0, s.cumsum()][k]
        cross = (total.sum() - 0.1 * x.sum()) / (n * (n - 1))
        return 100 * (cross / true - 1.9)

    rng = np.random.default_rng(7081)
    count = 80000
    prev = rng.standard_normal(count)
    mx = np.zeros(count)
    start = 0
    for t in (2, 4, 8, 16, 24, 48, 96, 192, 288):
        while start < t - 1:
            k = min(128, t - 1 - start)
            batch = rng.standard_normal((count, k))
            mx = np.maximum(mx, np.abs(np.diff(batch, axis=1, prepend=prev[:, None])).max(1))
            prev = batch[:, -1].copy()
            start += k
        if t in (48, 288):
            gain = score(mx)
            se = np.std([score(a) for a in np.array_split(mx, 20)], ddof=1) / np.sqrt(20)
            np.testing.assert_allclose(
                [gain, se], df.loc[t, ["loss_pct", "se_pct"]].to_numpy(dtype=float), atol=1.0e-6
            )
            print("Common level", t, gain, se)


if __name__ == "__main__":
    gaussian()
    update()
