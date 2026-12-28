"""Verify the CRPS rate for maximum absolute Gaussian changes."""

from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import ndtri

ROOT = Path(__file__).parent


def mean_abs(x, y):
    # All cross-pairs, including equal-index pairs, of equally sized samples.
    ys = np.sort(y)
    sums = np.r_[0, np.cumsum(ys)]
    k = np.searchsorted(ys, x)
    return ((2 * k - len(y)) * x + sums[-1] - 2 * sums[k]).mean() / len(y)


def estimates(x, b):
    # Use distinct paired draws to remove diagonal bias from U-statistics.
    N = len(x)
    native = mean_abs(x, x) * 0.5 * N / (N - 1)
    cross = (mean_abs(x, x * b) * N - (1 - b) * x.mean()) / (N - 1)
    revised = cross - b * native
    return native, revised, revised / native - 1


def block(seed, count, start=0):
    # One trajectory per row. Retain running maxima only.
    rng = np.random.default_rng(seed)
    prev = rng.standard_normal(count)
    mx = np.zeros(count)
    for t in (2, 4, 8, 16, 24, 48, 96, 192, 288, 512, 1024, 4096, 16384, 65536):
        n = t - 1
        if n > 4096 and count > 6000:
            count = 5000
            prev = prev[:count]
            mx = mx[:count]
        if n > 1024 and count > 26000:
            count = 24000
            prev = prev[:count]
            mx = mx[:count]
        while start < n:
            chunk = min(128, n - start)
            draws = rng.standard_normal((count, chunk))
            increments = np.diff(draws, axis=1, prepend=prev[:, None])
            mx = np.maximum(mx, np.abs(increments).max(1))
            prev = draws[:, -1].copy()
            start += chunk
        yield t, mx / np.sqrt(2.0)


def run():
    data = []
    for t, x in block(7081, 80000):
        u = ndtri(1 - 0.5 / (t - 1))
        for mode, b in [
            ("fixed_50", 0.5),
            ("fixed_10", 0.9),
            ("fixed_05", 0.95),
            ("boundary", 1 - 1 / max(u**2, 1.1)),
            ("small", 1 - 1 / max(u**3, 1.1)),
        ]:
            if mode in ("boundary", "small") and u <= 1.1:
                continue
            base, updated, loss = estimates(x, b)
            blocks = [estimates(s, b)[2] for s in np.array_split(x, 20)]
            a = (1 - b) * u * u
            approximation = 2 * np.log(np.cosh(a / 2)) / np.log(2)
            data.append(
                dict(
                    T=t,
                    reps=len(x),
                    mode=mode,
                    b=b,
                    prior=base,
                    rank_score=updated,
                    loss_pct=100 * loss,
                    se_pct=100 * np.std(blocks, ddof=1) / np.sqrt(20),
                    u=u,
                    scaled_prior=u * base,
                    scaled_shift=a,
                    limit_curve_pct=100 * approximation,
                )
            )
    tab = pd.DataFrame(data)
    tab.to_csv(ROOT / "growth.csv", index=False, float_format="%.9g")
    print(tab.pivot(index="T", columns="mode", values="loss_pct").round(2).to_string())
    ref = pd.read_csv(ROOT / "analytic.csv")
    for row in tab.query("T==2").itertuples():
        v = ref[ref.scale == row.b].ramp_loss.iloc[0]
        assert abs(v - row.loss_pct) < 5 * row.se_pct
    x = np.array([0.5, 2.0, 5.0, 4.0])
    y = x * 0.8
    np.testing.assert_allclose(mean_abs(x, y), np.abs(x[:, None] - y[None]).mean())


if __name__ == "__main__":
    run()
