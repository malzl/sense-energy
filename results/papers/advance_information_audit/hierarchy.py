"""Exploratory D1 partial-trust forecasts. Writes only anonymous aggregate tables.

Run from the repository root with .venv/bin/python -B results/papers/advance_information_audit/hierarchy.py
"""

import os
from pathlib import Path

os.environ["OPENBLAS_NUM_THREADS"] = os.environ["OMP_NUM_THREADS"] = "1"
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
R = ROOT / "results/experiments/hospital_forecast_v2"
MODELS = {
    "history": "large_c32768_none",
    "flag": "large_c32768_flag",
    "temperature": "large_c32768_temp",
    "climatology": "large_c32768_tempclim",
    "refit": "lgb_long_refit",
}
TAU = np.array([0.05, 0.1, 0.2, 0.25, 0.3, 0.4, 0.5, 0.6, 0.7, 0.75, 0.8, 0.9, 0.95])
W = [0, 1, 3, 6, 9, 11, 12]
TARGETS = ["half_hour", "daily_peak"]
STATS = ["wis", "coverage80", "width80", "median_bias", "wis_kwh"]
SHUFFLES = 8
SEED = 413
NDAYS = 342


def interpolate(x, xp, yp):
    """Linear interpolation on the last dimension, keeping constant tails."""
    i = np.clip(np.searchsorted(xp, x) - 1, 0, len(xp) - 2)
    frac = np.clip((x - xp[i]) / (xp[i + 1] - xp[i]), 0, 1)
    return yp[..., i] + frac * (yp[..., i + 1] - yp[..., i])


def score(y, q, scale):
    """Per trust-day, averaged over 48 slots or a single simultaneous daily maximum."""
    assert y.shape + (7,) == q.shape and np.all(np.diff(q, axis=-1) >= -1e-8)
    e = y[..., None] - q
    raw = 2 * np.mean(np.maximum(TAU[W] * e, (TAU[W] - 1) * e), axis=(-1, -2))
    cover = ((q[..., 1] <= y) & (y <= q[..., 5])).mean(-1)
    width = (q[..., 5] - q[..., 1]).mean(-1)
    bias = (q[..., 3] - y).mean(-1)
    return np.stack(
        [100 * raw / scale, 100 * cover, 100 * width / scale, 100 * bias / scale, raw], axis=-1
    )


def two_targets(y, sums, peaks, scale):
    return np.stack((score(y, sums, scale), score(y.max(-1, keepdims=True), peaks, scale)), axis=1)


def from_paths(y, paths, levels, scale):
    # Paths have axes (day, slot, scenario). Sum across sites *before* finding peaks.
    q = interpolate(TAU[W], levels, np.sort(paths, axis=-1))
    pk = interpolate(TAU[W], levels, np.sort(paths.max(axis=1, keepdims=True), axis=-1))
    return two_targets(y, q, pk, scale)


def evaluate(q, obs, current, donors, scales, seed):
    """Freeze each site's 48 marginal quantile functions across all coupling choices."""
    k = donors.shape[1]
    levels = (np.arange(k) + 0.5) / k
    z = q[current]
    scale = scales.sum()
    truth = obs[current].sum(axis=1)
    # If all site/slot ranks match, quantiles add across sites and max commutes with quantiles.
    exact = z[..., W].sum(axis=1)
    results = {"shared_exact": two_targets(truth, exact, exact.max(1, keepdims=True), scale)}
    marginals = interpolate(levels, TAU, z)
    results["shared"] = from_paths(truth, marginals.sum(axis=1), levels, scale)
    residual = (obs - q[..., 6]) / np.maximum(q[..., 11] - q[..., 1], 0.01 * scales[None, :, None])
    archive = residual[donors].transpose(0, 2, 3, 1)
    order = np.argsort(archive, axis=-1, kind="stable")
    rank = np.argsort(order, axis=-1)
    joint = np.take_along_axis(marginals, rank, axis=-1)
    assert np.array_equal(np.take_along_axis(joint, order, axis=-1), marginals)
    results["empirical"] = from_paths(truth, joint.sum(axis=1), levels, scale)
    if k == 28:
        # Preserve every site path, break only cross-site dependence. Average scores
        # from equal-size ensembles, using the same permutations for all models.
        rng = np.random.default_rng(seed)
        shuffled = []
        for _ in range(SHUFFLES):
            perm = rng.random((len(z), len(scales), 1, k)).argsort(-1)
            path = np.take_along_axis(joint, perm, axis=-1).sum(axis=1)
            shuffled.append(from_paths(truth, path, levels, scale))
        results["shuffled_sites"] = np.mean(shuffled, axis=0)
    return results


def panel(k, groups, cases, y, models):
    """Current day is scored only if all fixed roster sites have 48 original values."""
    data = {}
    ages, latest = [], []
    qualifying = pre_donor = 0
    retained = set()
    for r, group in enumerate(groups):
        complete = cases[cases.j.isin(group.j) & ~cases.clock_change & cases.observed.eq(48)]
        ix = (
            complete.pivot(index="day", columns="j", values="row").reindex(columns=group.j).dropna()
        )
        days = (ix.index - pd.Timestamp("2025-06-01")).days.to_numpy()
        assert np.all(np.diff(days) > 0)
        pre_donor += len(days)
        # At 16:30 D-1, the last fully observed calendar date is D-2.
        stop = np.searchsorted(days, days - 2, side="right")
        current = np.flatnonzero(stop >= k)
        if not len(current):
            continue
        donors = stop[current, None] - k + np.arange(k)
        assert donors.min() >= 0 and np.all(days[donors] <= days[current, None] - 2)
        rows = ix.to_numpy(dtype=int)
        closed = ix.index.to_numpy()[donors[:, -1]] + np.timedelta64(1, "D")
        issue = cases.issue.to_numpy()[rows[current]]
        assert np.all(closed[:, None] <= issue)
        assert np.all(issue == ix.index.to_numpy()[current, None] - np.timedelta64(450, "m"))
        qualifying += 1
        retained.update(group.j)
        ages.extend(days[current] - days[donors[:, 0]])
        latest.extend(days[current] - days[donors[:, -1]])
        obs = y[rows]
        assert np.isfinite(obs).all()
        for model, array in models.items():
            q = np.maximum(0, array[rows].astype(np.float64))
            assert np.isfinite(q).all() and (np.diff(q, axis=-1) >= 0).all()
            results = evaluate(q, obs, current, donors, group.scale_kwh.to_numpy(), SEED + r)
            for name, result in results.items():
                key = (model, name)
                if key not in data:
                    data[key] = np.full((NDAYS, len(groups), 2, len(STATS)), np.nan)
                data[key][days[current], r] = result
    assert qualifying == len(groups)
    mask = np.isfinite(data["flag", "empirical"][..., 0, 0])
    for value in data.values():
        assert (np.isfinite(value) == mask[..., None, None]).all()
    stats = dict(
        donors=k,
        trusts=qualifying,
        sites=len(retained),
        candidate_trust_days=NDAYS * len(groups),
        complete_trust_days=pre_donor,
        scored_trust_days=mask.sum(),
        slots=48 * mask.sum(),
        scored_dates=mask.any(1).sum(),
        min_trust_days=mask.sum(0).min(),
        max_trust_days=mask.sum(0).max(),
        median_oldest_days=np.median(ages),
        max_oldest_days=max(ages),
        min_latest_days=min(latest),
        max_latest_days=max(latest),
    )
    print(stats, flush=True)
    return data, mask, stats


def report(k, data, mask, block, scores, pairs, same_dates=False):
    # Jointly resample calendar dates across methods and trusts, retaining all trust denominators.
    nb = int(np.ceil(NDAYS / block))
    w = np.random.default_rng(SEED).multinomial(nb, np.ones(nb) / nb, size=3999)[
        :, np.arange(NDAYS) // block
    ]
    n = w @ mask.astype(float)
    ok = n.min(axis=1) > 0
    if block == 14:
        for (m, coupling), a in data.items():
            value = np.nanmean(np.where(mask[..., None, None], a, np.nan), axis=0).mean(axis=0)
            for target, row in zip(TARGETS, value, strict=True):
                scores.append(
                    dict(
                        donors=k,
                        common_56=same_dates,
                        trust_days=mask.sum(),
                        model=m,
                        coupling=coupling,
                        target=target,
                        **dict(zip(STATS, row, strict=True)),
                    )
                )

    def compare(key1, key2):
        delta = np.where(mask[..., None], data[key1][..., 0] - data[key2][..., 0], 0)
        trust = delta.sum(axis=0) / mask.sum(axis=0)[:, None]
        for h, target in enumerate(TARGETS):
            d = trust[:, h]
            draw = ((w[ok] @ delta[..., h]) / n[ok]).mean(axis=1)
            lo, hi = np.quantile(draw, [0.025, 0.975])
            loo = (d.sum() - d) / (len(d) - 1)
            pairs.append(
                dict(
                    donors=k,
                    common_56=same_dates,
                    trust_days=mask.sum(),
                    block_days=block,
                    draws=ok.sum(),
                    target=target,
                    model_a=key1[0],
                    coupling_a=key1[1],
                    model_b=key2[0],
                    coupling_b=key2[1],
                    change=d.mean(),
                    lo=lo,
                    hi=hi,
                    trusts_lower=(d < 0).sum(),
                    omit_trust_min=loo.min(),
                    omit_trust_max=loo.max(),
                )
            )

    for m in MODELS:
        compare((m, "empirical"), (m, "shared"))
        compare((m, "empirical"), (m, "shared_exact"))
        if k == 28:
            compare((m, "empirical"), (m, "shuffled_sites"))
    for name in sorted(set(k2 for m, k2 in data)):
        for a, b in (
            ("temperature", "climatology"),
            ("temperature", "flag"),
            ("flag", "history"),
            ("temperature", "history"),
            ("history", "refit"),
            ("temperature", "refit"),
        ):
            compare((a, name), (b, name))


def main():
    roster = pd.read_csv(R / "roster.csv")
    groups = [g.sort_values("j") for _, g in roster.groupby("trust") if len(g) > 1]
    cases = pd.read_parquet(R / "cases/d01.parquet")
    cases = cases[cases.split.eq("test") & cases.eligible].reset_index(drop=True)
    cases["row"] = np.arange(len(cases))
    with np.load(R / "panel.npz") as f:
        y = f["y"][
            cases["first"].to_numpy()[:, None] + np.arange(48), cases.j.to_numpy()[:, None]
        ].astype(float)
    assert (np.isfinite(y).sum(axis=1) == cases.observed).all()
    models = {k: np.load(R / f"forecasts/d01/{m}.npy", mmap_mode="r") for k, m in MODELS.items()}
    assert all(v.shape == (len(cases), 48, 13) for v in models.values())
    scores, pairs, panels = [], [], []
    archives = {}
    for k in (28, 14, 56):
        data, mask, stats = panel(k, groups, cases, y, models)
        panels.append(stats)
        archives[k] = (data, mask)
        report(k, data, mask, 14, scores, pairs)
        if k == 28:
            for block in (7, 28):
                report(k, data, mask, block, scores, pairs)
    for k in (14, 28, 56):
        data, mask = archives[k]
        shared = archives[56][1]
        assert not (shared & ~mask).any()
        report(k, data, shared, 14, scores, pairs, same_dates=True)
    for name, rows in (("scores", scores), ("pairs", pairs), ("panels", panels)):
        pd.DataFrame(rows).to_csv(HERE / f"hierarchy_{name}.csv", index=False, float_format="%.8f")


if __name__ == "__main__":
    main()
