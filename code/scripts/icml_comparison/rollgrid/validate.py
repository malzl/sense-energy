"""Small independent checks on the score, calendar and decision chronology."""

import argparse
import os

os.environ.update(
    CUDA_VISIBLE_DEVICES="",
    OPENBLAS_NUM_THREADS="1",
    MKL_NUM_THREADS="1",
    OMP_NUM_THREADS="1",
    NUMEXPR_NUM_THREADS="1",
)
import numpy as np
import pandas as pd
from evaluate import calibrated, controls, empirical, indices, lag_features, ridge_predict
from run_grid import (
    FACTORS,
    HORIZON,
    HOURS,
    INITIAL,
    LABELS,
    ORIGINS,
    OUT,
    PANELS,
    panel,
    path,
    samples,
    scores,
)


def check_score():
    """Common-rank discrete CRPS by direct enumeration of two independent draws."""
    rng = np.random.default_rng(42)
    for f in (1, 3, 5, 14):
        q = rng.normal(size=(8, 4, f, 9))
        y = rng.normal(size=(8, 4))
        result = scores(q, y)
        z = np.repeat(np.sort(q, axis=-1), [3, 2, 2, 2, 2, 2, 2, 2, 3], axis=-1)
        for k in range(10):
            if k:
                z = rng.permuted(z, axis=-1)
            mean = z.mean(2)
            enumerated = abs(mean - y[..., None]).mean(-1) - 0.5 * abs(
                mean[..., None] - mean[..., None, :]
            ).mean(axis=(-1, -2))
            if k == 0:
                np.testing.assert_allclose(result[..., 0], enumerated, atol=1e-12)
                np.testing.assert_allclose(empirical(mean, y)[..., 0], enumerated, atol=1e-12)
            assert np.all(enumerated >= result[..., 1] - 1e-12)
            assert np.all(enumerated <= result[..., 2] + 1e-12)


def check_inputs():
    """Piecewise linear seasonal lags are exact for hourly data with a constant slope."""
    stream = np.arange(8760, dtype=float)[None]
    for r in HOURS:
        x, y, _ = samples(stream, r)
        expected = ORIGINS[:, None] + np.arange(4) * r + (r - 1) / 2
        np.testing.assert_array_equal(y, expected)
        np.testing.assert_allclose(x[:, -1] + r, y[:, 0])
        history, week = lag_features(x, r)
        np.testing.assert_allclose(week, y - 168)
        lag = np.ceil((np.arange(4) + 1) * r / 24)
        np.testing.assert_allclose(history, y[..., None] - 24 * (lag[:, None] + np.arange(12)))
        assert (history.max((1, 2)) < ORIGINS).all()


def check_chronology():
    """Altering observations from the current origin cannot alter its selection or point forecast."""
    rng = np.random.default_rng(692)
    vals = rng.uniform(size=(72, 12, len(FACTORS)))
    features = rng.normal(size=(72, 12, 4, 8))
    truth = rng.normal(size=(72, 12, 4))
    point = ridge_predict(features, truth)
    for t in (24, 27, 51, 71):
        perturbed = vals.copy()
        perturbed[t:] = rng.uniform(0, 100, size=perturbed[t:].shape)
        for opts in ({}, {"frozen": True}, {"subset": [0, 3]}, {"per_series": True}):
            np.testing.assert_array_equal(
                indices(vals, **opts)[: t - INITIAL + 1],
                indices(perturbed, **opts)[: t - INITIAL + 1],
            )
        new = truth.copy()
        new[t:] += 200
        other = ridge_predict(features, new)
        np.testing.assert_allclose(point[: t + 1], other[: t + 1])
        atoms = point[t] + truth[8:t] - point[8:t]
        expected = empirical(atoms.transpose(1, 2, 0), truth[t])
        np.testing.assert_allclose(calibrated(truth, point, 8)[t], expected)
        np.testing.assert_allclose(
            calibrated(new, other, 8)[t], empirical(atoms.transpose(1, 2, 0), new[t])
        )


def check_tables(name):
    """Check all choices by direct loops over prior origins and recompute the pair differences."""
    hourly, scale = panel(name)
    choices = pd.read_csv(OUT / f"{name}_choices.csv")
    pairs = pd.read_csv(OUT / f"{name}_pairs.csv")
    assert len(choices) == (len(ORIGINS) - INITIAL) * 2 * len(HOURS)
    for r in HOURS:
        both = [np.load(path(name, r, f), mmap_mode="r") for f in FACTORS]
        assert all(a.shape == (len(ORIGINS), len(scale), 4, len(LABELS)) for a in both)
        seasonal = controls(hourly, scale, r)
        for value, h in [("matched", HORIZON[r]), ("four", 4)]:
            df = choices[(choices.grid_hours == r) & (choices.variant == value)]
            tab = pairs[
                (pairs.grid_hours == r) & (pairs.variant == value) & (pairs.method == "rolling")
            ]
            # Independent aggregation over origins, blocks and series.
            raw = np.stack(
                [(a[:, :, :h, 0] / scale[None, :, None]).mean(axis=(1, 2)) * 100 for a in both]
            )
            chosen = []
            for row in df.itertuples():
                j = raw[:, : row.origin].mean(1).argmin()
                assert FACTORS[j] == row.factor
                assert row.past_origins == row.origin
                chosen.append(raw[j, row.origin])
            np.testing.assert_allclose(chosen, df.rolling_crps)
            for k, raw_factor in [("slots24", r), ("slots48", 2 * r), ("direct", 1)]:
                np.testing.assert_allclose(
                    df[k + "_crps"], raw[FACTORS.index(raw_factor), INITIAL:]
                )
            for k, s in seasonal.items():
                np.testing.assert_allclose(df[k + "_crps"], s[INITIAL:, :, :h, 0].mean((1, 2)))
            for row in tab.itertuples():
                alt = df.rolling_crps.to_numpy()
                ref = df[row.reference + "_crps"].to_numpy()
                np.testing.assert_allclose(row.gain, 100 * (1 - alt.sum() / ref.sum()), atol=1e-10)
                assert row.diff_lower <= row.diff + 1e-9 and row.diff <= row.diff_upper + 1e-9
    print(name, "passed")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", choices=list(PANELS))
    args = parser.parse_args()
    check_score()
    check_inputs()
    check_chronology()
    for name in [args.source] if args.source else PANELS:
        check_tables(name)
