"""Independent domain check on already explored public PathFM outputs."""

import sys
from pathlib import Path

import numpy as np
from member_risk import risk, robust_table
from weather_budget import thin
from weather_contrast import M, integrate, losses, recover

sys.path.insert(
    0, str(Path("results/papers/icml_literature_review/pfn_general/calibration").resolve())
)
from public_inputs import TEMP, tasks  # noqa: E402

SIZE = 64


def experiment():
    a, b = losses(SIZE)
    coeff, err = recover(M, a - b)
    assert err < 1e-12
    s, t = losses(M)
    naive = thin(SIZE, M) @ (s - t)
    robust = robust_table(a - b, M, 64)
    tables = (s - t, coeff, robust, (s - t + coeff) / 2)
    print("Order of methods is naive, unbiased, minimax, half")
    print(
        "worst threshold MSE at 64",
        [float(risk(thin(SIZE, M), table[:, 0], (a - b)[:, 0], 64).max()) for table in tables],
    )
    rng = np.random.default_rng(20261225)
    exact, expected, draws = [], [], []
    count = 0
    print(
        "Gaps as % of raw PathFM CRPS | task cases leads exact64 expected_naive4 one_draw_per_method SD_per_method"
    )
    for name, _family, sel, ctx, y, _eligible in tasks():
        with np.load(TEMP / f"paths_{name}.npz") as f:
            np.testing.assert_array_equal(f["sel"], sel)
            x = f["forecast"].astype(float)
        assert x.shape == (len(y), SIZE, y.shape[1])
        scale = np.nanmean(np.abs(ctx.astype(float)), axis=1)
        assert np.isfinite(scale).all() and (scale > 0).all()
        cases, horizon = y.shape
        assert cases == 64
        count += cases
        x = (x / scale[:, None, None]).transpose(0, 2, 1)
        full = x.reshape(-1, SIZE)
        y = (y / scale[:, None]).ravel()
        assert np.isfinite(full).all() and np.isfinite(y).all()
        crps = np.abs(full - y[:, None]).mean() - np.sort(full, axis=1).mean(0) @ (
            (2 * np.arange(SIZE) + 1 - SIZE) / SIZE**2
        )
        assert crps > 0
        factor = 100 / crps
        exact.append(integrate(full, y, a - b).mean() * factor)
        expected.append(integrate(full, y, naive).mean() * factor)
        samples = []
        for _ in range(200):
            ix = rng.random((cases, SIZE)).argsort(1)[:, :M]
            small = np.take_along_axis(x, ix[:, None, :], axis=2).reshape(-1, M)
            z = np.sort(small, axis=1)
            lo, hi = z[:, :-1], z[:, 1:]
            point = np.clip(y[:, None], lo, hi)
            widths = np.column_stack(((point - lo).mean(0), (hi - point).mean(0)))
            vals = np.array([np.sum(widths * gap[1:-1]) * factor for gap in tables])
            if not samples:
                np.testing.assert_allclose(
                    vals, [integrate(small, y, gap).mean() * factor for gap in tables], atol=1e-10
                )
            samples.append(vals)
        draws.append(np.array(samples))
        print(
            name,
            cases,
            horizon,
            np.r_[exact[-1], expected[-1], samples[0], np.std(samples, axis=0, ddof=1)].round(4),
        )
    exact, expected, draws = np.array(exact), np.array(expected), np.array(draws)
    print("Cases", count, "tasks", len(exact))
    print(
        "Mean absolute expected bias in raw-score percentage points",
        np.abs(expected - exact).mean(),
    )
    print("Expected naive reversals", np.sum(exact * expected < 0))
    flips = (1 - np.sign(draws * exact[:, None, None])) / 2
    regret = (flips * np.abs(exact[:, None, None])).mean(0)
    print(
        "Resamples",
        len(regret),
        "Monte Carlo SE for regret",
        regret.std(0, ddof=1) / np.sqrt(len(regret)),
    )
    print(
        "Tasks with lower mean regret than naive",
        np.sum(flips.mean(1)[:, 1:] < flips.mean(1)[:, :1], axis=0),
    )
    print("Mean reversals per draw", flips.sum(0).mean(0))
    print(
        "Mean regret in raw-score percentage points",
        (flips * np.abs(exact[:, None, None])).mean((0, 1)),
    )
    print(
        "Mean absolute error, percentage points", np.abs(draws - exact[:, None, None]).mean((0, 1))
    )
    print("RMSE, percentage points", np.sqrt(((draws - exact[:, None, None]) ** 2).mean((0, 1))))
    print(
        "Tasks with lower MAE than naive (unbiased, minimax, half)",
        np.sum(
            np.abs(draws - exact[:, None, None]).mean(1)[:, 1:]
            < np.abs(draws - exact[:, None, None]).mean(1)[:, :1],
            axis=0,
        ),
    )


if __name__ == "__main__":
    experiment()
