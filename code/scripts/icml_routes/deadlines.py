"""Exploratory deadline selection on existing SENSE CPU medians. Run from repo root.

No writes. Output includes all pairs from nine fixed arms. Each model sees the
same deadline on a site-day. The policy maximizes the gap against the model
with lower average loss over the two fixed deadlines in the first period.
This is a stress test, not a deployed policy or a test of statistical significance.
"""

import itertools
import os
from pathlib import Path

for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[name] = "1"

import numpy as np  # noqa: E402

ROOT = Path("results/experiments/clinical_review/profiles/rolling/private")
ARMS = ("calendar", "refit", "uni", "control", "full", "lear", "tiny", "sarima", "ewma")
with np.load(ROOT / "main.npz", allow_pickle=False) as panel:
    anchors, wall, scale, ok, y, split = (
        panel[k] for k in ("anchors", "wall", "scale", "ok", "y", "split")
    )
    week_end = (panel["weekday"][anchors + 15] >= 5)[:, None]
day = wall[anchors + 15].astype("datetime64[ns]").astype("datetime64[D]")
assert np.all(np.diff(day) > np.timedelta64(0, "D"))
assert np.all(wall[anchors + 15] == day.astype("datetime64[ns]").astype("i8"))
assert np.all(wall[anchors + 62] == wall[anchors + 15] + 47 * 1800 * 10**9)
dev = day <= np.datetime64("2025-09-30")
test = day >= np.datetime64("2025-10-02")
assert wall[anchors[dev][-1] + 63] <= wall[anchors[test][0]]
eligible = ok[anchors]  # 16:30 only. Never filter policy allocation on a later record.
quota = eligible.sum(1) // 2
prob = quota[:, None] / eligible.sum(1)[:, None]


def loss(arm, filename, offset):
    with np.load(ROOT / "cpu_residuals" / arm / filename, allow_pickle=False) as z:
        np.testing.assert_array_equal(z["anchors"], anchors)
        np.testing.assert_array_equal(z["scale"], scale)
        np.testing.assert_array_equal(z["split"], split)
        (k,) = np.flatnonzero(z["offsets"] == offset)
        np.testing.assert_array_equal(z["wall_ns"][:, k], wall[anchors + offset])
        # Median error is normalized by site training mean. Same midnight-to-midnight target.
        err = z["error"][:, k, :, 15 - offset : 63 - offset].astype(float)
    return 100 * np.mean(np.abs(err), axis=2)


def allocate(score):
    # Exactly floor(n/2) early out of sites eligible at 16:30 on each date.
    order = np.argsort(np.where(eligible, -score, np.inf), axis=1, kind="stable")
    selected = np.argsort(order, axis=1) < quota[:, None]
    assert np.array_equal(selected.sum(1), quota)
    assert not np.any(selected & ~eligible)
    return selected


def predictors():
    # Raw history only (no imputation from the panel), meter scale from pre-study period.
    pieces = []
    for lag in (0, 48, 336):
        ix = anchors[:, None] - np.arange(1, 13)[None] - lag
        assert np.all(ix < anchors[:, None])
        vals = y[ix] / scale
        count = np.isfinite(vals).sum(1)
        level = np.nansum(vals, axis=1) / count.clip(1)
        var = np.nansum((vals - level[:, None]) ** 2, axis=1) / count.clip(1)
        pieces.extend((np.where(count, level, 1.0), np.sqrt(var), count / 12))
    delta, weekly = pieces[0] - pieces[3], pieces[0] - pieces[6]
    pieces.extend([delta, weekly, abs(delta), abs(weekly)])
    return np.stack(pieces + [p * week_end for p in pieces], axis=-1), abs(weekly)


x, surprise = predictors()
early = np.stack([loss(a, "daily.npz", 0) for a in ARMS], axis=2)
late = np.stack([loss(a, "6h.npz", 12) for a in ARMS], axis=2)
assert (np.isfinite(early) == np.isfinite(early[..., :1])).all()
assert (np.isfinite(late) == np.isfinite(late[..., :1])).all()
# Hold the early forecast if 22:30 cannot be issued. Score only complete target days.
valid = eligible & np.isfinite(early[..., 0])
fallback = valid & ~np.isfinite(late[..., 0])
late = np.where(fallback[..., None], early, late)
train = valid & dev[:, None]
evaluate = valid & test[:, None]
print(
    f"Training {day[dev][0]} to {day[dev][-1]}, {train.sum()} site-days. Evaluation {day[test][0]} to {day[test][-1]}, {test.sum()} dates, {evaluate.sum()} scored of {eligible[test].sum()} eligible, {fallback[test].sum()} late fallbacks."
)
print(
    f"Early quota among eligible {quota[test].sum() / eligible[test].sum():.4f}, expected random share on scored cases {np.broadcast_to(prob, valid.shape)[evaluate].mean():.4f}."
)

# Orient pairs only with earlier dates. One ridge fit jointly estimates each arm's
# update gain. The predicted gain difference determines the stress policy.
gain = np.where(valid[..., None], early - late, 0)
means = (early[train] + late[train]).mean(0) / 2
x = ((x - x[train].mean(0)) / np.maximum(x[train].std(0), 1e-6)).clip(-5, 5)
sites = np.broadcast_to(np.eye(len(scale)), (*valid.shape, len(scale)))
x = np.concatenate((sites, x), axis=-1)
coef = np.linalg.solve(x[train].T @ x[train] + 40 * np.eye(x.shape[-1]), x[train].T @ gain[train])
est = x @ coef
static = gain[dev].sum(0) / train.sum(0).clip(1)[:, None]
# Date block resampling keeps entire allocation groups together. Conditional on panel and rules.
block = (day[test] - day[test][0]).astype(int) // 14
rng = np.random.default_rng(413)
weights = rng.exponential(size=(3999, int(block.max()) + 1))[:, block]
den = weights @ evaluate[test].sum(1)
assert np.all(den > 0)


def average(v):
    return v[evaluate].mean()


def interval(v):
    """Pointwise 95% resampling intervals, unadjusted for the exploratory comparisons."""
    w = np.where(evaluate, v, 0.0)[test].sum(1)
    return tuple(np.quantile((weights @ w) / den, [0.025, 0.975]))


print(
    "A,B,dev16,dev22,fixed16,fixed22,random,static,surprise,ridge,oracle,ridge_early_share,ridge_lo,ridge_hi,ridge_minus_random_lo,ridge_minus_random_hi"
)
counts = np.zeros(7, dtype=int)
for i, j in itertools.combinations(np.argsort(means), 2):
    e, at_late = early[:, :, i] - early[:, :, j], late[:, :, i] - late[:, :, j]
    d = gain[:, :, i] - gain[:, :, j]
    coin = at_late + prob * d
    site = at_late + allocate(static[:, i] - static[:, j]) * d
    trigger = at_late + allocate(surprise) * d
    choice = allocate(est[:, :, i] - est[:, :, j])
    ridge = at_late + choice * d
    oracle = at_late + allocate(d) * d
    assert average(oracle) + 1e-7 >= max(map(average, (coin, site, trigger, ridge)))
    results = [
        e[train].mean(),
        at_late[train].mean(),
        *map(average, (e, at_late, coin, site, trigger, ridge, oracle)),
        average(choice),
        *interval(ridge),
        *interval(ridge - coin),
    ]
    print(",".join([ARMS[i], ARMS[j], *(f"{value:.5f}" for value in results)]))
    fixed_dev = max(results[:2]) < 0
    fixed_both = fixed_dev and max(results[2:4]) < 0
    counts += [1, fixed_dev, fixed_both, *(fixed_both and v > 0 for v in results[5:9])]
print(
    "Pairs, earlier fixed wins at both deadlines, wins at both deadlines in both periods, then reversals among these by site, surprise, ridge, hindsight:",
    *counts,
)

# Secondary diagnostic, added after seeing the ranking results. Each model
# optimizes its own error with the same quota and features. No cross-site
# transfer of newly observed information is permitted. Largest predicted
# reductions earn a later update. Differences below are in scaled MAE points.
print(
    "arm,early,late,random,static,surprise,ridge,oracle,ridge_minus_static_lo,ridge_minus_static_hi"
)
for i, arm in enumerate(ARMS):
    d = gain[:, :, i]
    at_late = late[:, :, i]
    site = at_late + allocate(-static[:, i]) * d
    ridge = at_late + allocate(-est[:, :, i]) * d
    coin = at_late + prob * d
    trigger = at_late + allocate(-surprise) * d
    oracle = at_late + allocate(-d) * d
    assert average(oracle) - 1e-7 <= min(map(average, (coin, site, trigger, ridge)))
    stats = [
        *map(average, (early[:, :, i], at_late, coin, site, trigger, ridge, oracle)),
        *interval(ridge - site),
    ]
    print(",".join([arm, *(f"{value:.5f}" for value in stats)]))
