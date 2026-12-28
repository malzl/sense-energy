"""Numerical reference checks for demand calibration and dependence experiments."""

import numpy as np
from demand_copulas import NAMES, PROBS, M, score_paths, templates
from grid import load
from isotonic_demand import GRID, cdf_fit, contribution, corrections, event_probability, pav, update
from isotonic_source import PRIVATE
from recalibrate import ROOT, SITE, WINDOW
from scipy.optimize import isotonic_regression
from verify import exact


def checks():
    rng = np.random.default_rng(20261222)
    for key in ["solar", "c2"]:
        with np.load(SITE / f"{key}_1440.npz") as f:
            p = f["p"]
        for _ in range(10):
            weights = rng.uniform(0.1, 10, len(p))
            target = rng.random(len(p))
            ref = isotonic_regression(target, weights=weights).x
            np.testing.assert_allclose(pav(target * weights, weights), ref, atol=1e-12)
            q = np.maximum(0, np.sort(rng.normal(size=len(p))))
            for t in (0, q[len(p) // 2], q[0], q[-1], rng.random()):
                assert abs(event_probability(q, p, t) - exact(q, p, 0.9, t)[2]) < 1e-10
        # Linear quantile curve with a known observation: the positive lengths
        # integrate the verifying indicator exactly, including the cut interval.
        x = np.broadcast_to(p, (1, 336, len(p))).copy()
        y = np.full((1, 336), 0.634)
        f = np.zeros((7, 2, len(GRID)))
        day, hits, _ = contribution(x, p, y, np.ones(1), 33, f)
        np.testing.assert_allclose(day[0, 0, 0, 0, :-1], 12 * np.diff(p))
        np.testing.assert_allclose(
            day[0, 0, 0, 1, :-1], 12 * np.maximum(0, p[1:] - np.maximum(0.634, p[:-1]))
        )
        assert np.all(np.diff(cdf_fit(day[0, 0, 0], p, 14 * 12)) >= 0)
        np.testing.assert_array_equal(cdf_fit(day[0, 0, 0] * 0, p, 14), np.arange(len(p)))
        starts = load("main")["anchors"]
        left, right = [0] * 7, [0] * 7
        freq = []
        days = []
        total = np.zeros_like(day)
        for k, b in enumerate(starts):
            update(total, f, days, freq, starts, k, left, right)
            for d in range(7):
                ends = starts + 48 * (d + 1)
                n = ((ends <= b) & (ends > b - WINDOW * 48)).sum()
                assert total[0, d, 0, 0, -1] == 12 * n and f[d, 0].sum() == 48 * n
            days.append(day)
            freq.append(hits)
        ini = corrections(np.zeros_like(day), p)
        np.testing.assert_array_equal(ini, np.broadcast_to(np.arange(len(p)), ini.shape))
        with (
            np.load(PRIVATE / "isotonic" / (key + "_00.npz")) as a,
            np.load(ROOT / (key + "_00.npz")) as z,
        ):
            np.testing.assert_array_equal(a["support"], z["support"])
            np.testing.assert_allclose(
                a["event"][..., 0], z["blocks"][0, ..., 9], rtol=1e-5, atol=2e-6
            )
        weights = np.interp(PROBS, p, np.arange(len(p)))
        assert np.unique(np.r_[np.floor(weights), np.ceil(weights)]).size == len(p)
    y = rng.normal(size=(56, 48))
    t = templates(y, y, 27)
    np.testing.assert_array_equal(t, templates(y, y, 27))
    assert np.all(templates(y[:13], y[:13], 27)[2:] == t[0])
    x = np.sort(rng.uniform(size=(48, M)), axis=1)
    true = rng.uniform(size=48)
    out = np.zeros((len(t), 11))
    for afternoon in (True, False):
        out[:] = 0.0
        score_paths(x, true, t, 2.0, afternoon, out)
        for j in range(len(NAMES)):
            z = np.take_along_axis(x, t[j], axis=1)
            np.testing.assert_array_equal(np.sort(z, axis=1), x)
            subset = slice(24, 36) if afternoon else slice(None)
            for i, vals, target, scale in [
                (0, z.max(0), true.max(), 4.0),
                (5, z[subset].sum(0), true[subset].sum(), 2.0),
            ]:
                ref = (
                    np.abs(vals - target).mean()
                    - 0.5 * np.abs(vals[:, None] - vals[None, :]).mean()
                )
                np.testing.assert_allclose(out[j, i], ref * scale, atol=1e-10)
            vario = []
            for lag in (1, 6, 24):
                a = np.sqrt(np.abs(z[lag:] - z[:-lag])).mean(1)
                b = np.sqrt(np.abs(true[lag:] - true[:-lag]))
                vario.append(np.mean((a - b) ** 2))
            np.testing.assert_allclose(out[j, 10], np.mean(vario))
    print(
        "Both grids, PAVA, timestamps, exceedances and all eight marginal and path checks passed."
    )


if __name__ == "__main__":
    checks()
