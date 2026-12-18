"""CPU check of profile matching for a new unit on a new date. See PROFILE_RISK.md."""

from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd

OUT = Path(__file__).resolve().parents[3] / "results/experiments/icml_scout/transfer"
SEED, REPS, BATCH = 20261218, 8192, 128
GROUPS, UNITS, DATES = 8, (4, 32, 256), (4, 16)
RHOS = (0, 0.25, 0.5, 1)
SIGNS = np.tile([-1, 1], GROUPS // 2).astype(np.int8)
# Coefficients in 32nds of probability. Swapping the date loadings fixes c² + h².
UNIT = 6
LOADINGS = {"common": (5, 0), "interaction": (3, 4)}


def panels(rng, rho, common, interaction):
    """Draw X = 1{Y = -1} for Y in {-1, +1}, nested across sample sizes."""
    m, d = max(UNITS), max(DATES)
    a = rng.integers(8, size=(BATCH, GROUPS, m, 1), dtype=np.int8)
    unit = np.where(a < 4 * (1 + rho), 1, -1).astype(np.int8) * SIGNS[None, :, None, None]
    date = 2 * rng.integers(2, size=(BATCH, 1, 1, d), dtype=np.int8) - 1
    local = 2 * rng.integers(2, size=(BATCH, GROUPS, 1, d), dtype=np.int8) - 1
    p32 = 16 + UNIT * unit + common * date + interaction * local
    return rng.integers(32, size=p32.shape, dtype=np.int8) < p32


def moments(x):
    """Average products within a group minus between groups, excluding shared indices."""
    _, g, m, d = x.shape
    rows = x.sum(axis=3, dtype=float)
    cols = x.sum(axis=2, dtype=float)
    total = rows.sum(axis=2)
    within = (total**2).sum(axis=1)
    same_unit = (rows**2).sum(axis=(1, 2))
    same_date = (cols**2).sum(axis=(1, 2))
    cells = total.sum(axis=1)  # X squared = X
    between = cells**2 - within
    between_same_date = (cols.sum(axis=1) ** 2).sum(axis=1) - same_date
    # Between distinct groups all units are distinct, even with the same row number.
    cross = (between - between_same_date) / (g * (g - 1) * m**2 * d * (d - 1))
    scale = 2 * (1 - 1 / g)
    both = (within - same_unit - same_date + cells) / (g * m * (m - 1) * d * (d - 1))
    units_only = (within - same_unit) / (g * m * (m - 1) * d**2)
    dates_only = (within - same_date) / (g * m**2 * d * (d - 1))
    return (
        total / (m * d),
        scale * (both - cross),
        scale * (units_only - between / (g * (g - 1) * (m * d) ** 2)),
        scale * (dates_only - cross),
    )


def exact(rho, common, interaction, m, d):
    a, c, h = UNIT / 32, common / 32, interaction / 32
    unit = a**2 * (1 - rho**2)
    residual = 0.25 - a**2 - c**2 - h**2
    scale = 2 * (1 - 1 / GROUPS)
    b = 2 * (a * rho) ** 2
    u, i, r = scale * unit, scale * h**2, scale * residual
    v = u / m + i / d + r / (m * d)
    pool = 0.5 + 2 * (c**2 / d + (unit / m + h**2 / d + residual / (m * d)) / GROUPS)
    return b, u, i, r, v, pool


def summary(name, values, truth=None):
    avg, se = values.mean(), values.std(ddof=1) / np.sqrt(len(values))
    result = {name: avg, name + "_se": se}
    if truth is not None:
        result[name + "_exact"] = truth
        if abs(avg - truth) > 5 * se + 1e-12:
            raise AssertionError((name, avg, se, truth))
    return result


def evaluate(rho, mode, m, d, samples):
    profile, bhat, units_only, dates_only = map(np.concatenate, zip(*samples, strict=True))
    pooled = profile.mean(axis=1, keepdims=True)
    delta = profile - pooled
    qhat = 2 * (delta**2).mean(axis=1)
    raw = np.divide(bhat, qhat, out=np.zeros_like(bhat), where=qhat > 0)
    b, u, i, r, v, pool = exact(rho, *LOADINGS[mode], m, d)
    target = 0.5 + (UNIT / 32) * rho * SIGNS
    key = dict(rho=rho, date_effect=mode, m=m, D=d, reps=REPS)
    checks = dict(
        **key,
        U=u,
        I=i,
        R=r,
        **summary("B", bhat, b),
        **summary("B_disjoint_units_only", units_only, b + i / d),
        **summary("B_disjoint_dates_only", dates_only, b + u / m),
        **summary("V", qhat - bhat, v),
        **summary("V_direct", 2 * ((delta - (target - 0.5)) ** 2).mean(axis=1), v),
        zero_denominator=(qhat == 0).mean(),
        negative_weight=(raw < 0).mean(),
        above_one=(raw > 1).mean(),
    )

    def risk(p):
        # CRPS via expected absolute distances, integrating the fresh target exactly.
        return (2 * (p * (1 - target) + (1 - p) * target - p * (1 - p))).mean(axis=1)

    baseline = risk(pooled)
    scores = []
    for method, w in (
        ("pool", 0.0),
        ("match", 1.0),
        ("half", 0.5),
        ("oracle", b / (b + v)),
        ("estimated", raw.clip(0, 1)),
        ("unconstrained_projected", raw),
    ):
        p = pooled + np.asarray(w).reshape(-1, 1) * delta
        loss = risk(p.clip(0, 1))
        fixed = np.isscalar(w)
        gain = 2 * w * b - w**2 * (b + v) if fixed else None
        scores.append(
            dict(
                **key,
                method=method,
                weight_mean=np.mean(w),
                invalid_fraction=((p < 0) | (p > 1)).mean(),
                **summary("crps", loss, pool - gain if fixed else None),
                **summary("gain", baseline - loss, gain),
            )
        )
    return checks, scores


def main():
    rng = np.random.default_rng(SEED)
    checks, scores = [], []
    for rho, mode in product(RHOS, LOADINGS):
        samples = {size: [] for size in product(UNITS, DATES)}
        for _ in range(REPS // BATCH):
            x = panels(rng, rho, *LOADINGS[mode])
            for (m, d), batches in samples.items():
                batches.append(moments(x[:, :, :m, :d]))
        for (m, d), batches in samples.items():
            check, risks = evaluate(rho, mode, m, d, batches)
            checks.append(check)
            scores.extend(risks)
    OUT.mkdir(exist_ok=True, parents=True)
    for name, records in (("profile_moments", checks), ("profile_risk", scores)):
        pd.DataFrame(records).to_csv(OUT / f"{name}.csv", index=False, float_format="%.10g")
        print(f"{name}: {len(records)} rows")


if __name__ == "__main__":
    main()
