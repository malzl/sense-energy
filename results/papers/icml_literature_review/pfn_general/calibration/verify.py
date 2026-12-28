"""Reproduce the public estimates from task scores. No GPU or raw SENSE data."""

from pathlib import Path

import numpy as np
import pandas as pd
from scipy.integrate import quad
from scipy.special import ndtr

BASE = Path(__file__).parent


def tables(label):
    return pd.read_csv(BASE / f"{label}_scores.csv")


def get(label, metric, method, ref):
    df = tables(label)
    vals = df[(df.metric == metric) & (df.method == method) & (df.ref == ref)]
    assert len(vals) == 1
    return vals.iloc[0]


def check_public(label):
    raw = pd.read_csv(BASE / f"{label}_raw.csv")
    score = tables(label)
    meta = raw.drop_duplicates("task")
    assert not raw.duplicated(["task", "method"]).any()
    assert len(meta) == score.units.iloc[0]
    assert meta.cases.sum() == score.cases.iloc[0]
    keys = pd.factorize(meta.family)[0]
    assert len(set(keys)) == score.groups.iloc[0]
    w = np.random.default_rng(71921).exponential(size=(2999, max(keys) + 1))[:, keys]
    w /= w.sum(axis=1, keepdims=True)
    for metric, df in score.groupby("metric"):
        mat = raw.pivot(index="task", columns="method", values=metric).loc[meta.task]
        logs = np.log(mat.to_numpy().clip(min=1e-12))
        assert np.isfinite(logs).all()
        vals = w @ logs
        avg = logs.mean(0)
        for ref, g in df.groupby("ref"):
            idx = mat.columns.get_loc(ref)
            order = g.set_index("method").loc[mat.columns]
            gain = 100 * (1 - np.exp(avg - avg[idx]))
            lo, hi = np.percentile(
                100 * (1 - np.exp(vals - vals[:, idx, None])), [2.5, 97.5], axis=0
            )
            np.testing.assert_allclose(
                order[["gain", "low", "high"]].to_numpy(),
                np.stack([gain, lo, hi], axis=1),
                rtol=1.0e-7,
                atol=2.0e-6,
            )
    if label in ["public_16", "public_32", "public_64"]:
        assert len(meta) == 31 and meta.family.nunique() == 17 and (meta.cases == 64).all()
        for prefix in ["full_", "cap_"]:
            vals = raw[raw.method.str.startswith(prefix)].pivot(
                index="task", columns="method", values="step"
            )
            assert np.ptp(vals.to_numpy(), axis=1).max() < 1.0e-10
    return len(score)


def checks():
    n = sum(
        check_public(f.name[:-8]) for f in BASE.glob("*_raw.csv") if f.name != "horizons_raw.csv"
    )
    print(n, "public comparisons and paired intervals reproduced from task scores")
    a = pd.read_csv(BASE / "horizons_raw.csv")
    for row in pd.read_csv(BASE / "horizons.csv").itertuples():
        mat = a[a["T"] == row.T].pivot(index=["task", "group"], columns="method", values="ramp")
        assert len(mat) == 8 and mat.index.get_level_values("group").nunique() == 5
        gain = 100 * (1 - np.exp(np.log(mat[row.method] / mat[row.ref]).mean()))
        np.testing.assert_allclose(gain, row.gain, rtol=1e-5, atol=1e-6)
    print("All nested horizon comparisons reproduced")
    for prefix, count, targets in [
        ("early", 23701, [11.11, 7.28, 6.37, 1.73, 0.50]),
        ("nhs", 21240, [11.54, 7.31, 6.64, 2.23, 0.58]),
    ]:
        label = f"{prefix}_tempclim_temp"
        df = tables(label)
        assert (df.cases == count).all() and (df.units == 77).all() and (df.groups == 18).all()
        for metric, num in zip(["average", "peak", "step", "ramp", "increment"], targets):
            np.testing.assert_allclose(get(label, metric, "rank", "prior").gain, num, atol=0.005)
        assert get(label, "step", "pairs", "rank").gain == 0
        row = get(label, "ramp", "pairs", "rank")
        assert row.low < 0 < row.high
    other = pd.read_csv(BASE / "optimality/SENSE_transfer.csv")
    for method, key in [("Full pairs", "full_pairs"), ("Capped pairs", "cap_pairs")]:
        for ref, code in [
            ("PathFM", "native"),
            ("Full ranks", "full_rank"),
            ("Capped ranks", "cap_rank"),
        ]:
            raw = other[
                (other.method == method) & (other.reference == ref) & (other.metric == "ramp")
            ].gain.item()
            row = get("nhs_cross", "ramp", key, code)
            np.testing.assert_allclose(row.gain, raw, atol=2.0e-6)
            assert row.cases == 1540 and row.units == 77
    for target, method in [
        ("nhs_intervals", "full_pairs"),
        ("nhs_intervals_cap", "cap_pairs"),
        ("nhs_weather_intervals", "weather_pairs"),
    ]:
        for metric in ["step", "increment", "ramp", "peak", "average"]:
            np.testing.assert_allclose(
                get(target, metric, "pairs", "native").gain,
                get("nhs_cross", metric, method, "native").gain,
                atol=1.0e-6,
            )
    print("Hospital summary counts, fixed values, both periods and cross-model consistency checked")
    for row in pd.read_csv(BASE / "analytic.csv").itertuples():
        risk = quad(lambda u: 4 * (ndtr(u / row.scale) - ndtr(u)) ** 2, 0, np.inf, epsabs=1e-12)[0]
        np.testing.assert_allclose(
            row.ramp_loss, 100 * risk / ((2 / np.pi) ** 0.5 * (2**0.5 - 1)), atol=1e-7
        )
    a = pd.read_csv(BASE / "resolution.csv")
    grid = a[a.method.isin(["rank", "constant", "pairs"])]
    assert (grid.rate_crps + 1e-6 >= grid.fraction_moving**2 * (grid.N / grid.m - 1)).all()
    assert (grid.end_excess + 1e-6 >= (1 - grid.fraction_moving) ** 3 / 3).all()
    z = a[a.method == "strata"]
    assert z.rate_crps.abs().max() < 1e-9 and (z.step_excess <= 1 / (3 * z.m**2) + 1e-9).all()
    assert (z.end_excess <= 1 / (3 * z.m**2) + 1e-9).all()
    print("Analytic CRPS, representation bounds and construction checked")


if __name__ == "__main__":
    checks()
