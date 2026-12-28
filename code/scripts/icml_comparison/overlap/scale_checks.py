"""CPU audit of paired direct and repeated 90-minute forecasts.

Read only the archived panel, frozen losses and the twelve loss arrays per
source. Compare the reconstructed estimates to the primary estimates after
the calculation. The output files contain only aggregate statistics.
"""

import os
from pathlib import Path

import numpy as np
import pandas as pd

OUT = Path(__file__).resolve().parents[4] / "results/experiments/icml_comparison/overlap"
SEEDS = (103, 239, 379)
DRAWS = 3999


def seasonal_losses(d, ids):
    """Same 112 observed 90-minute means and same 5-step gap as the direct model."""
    origin = d["origin"]
    j = d["j"]
    panel = d["x"]
    context = panel[j[:, None], origin[:, None] + np.arange(-336, 0)]
    np.testing.assert_array_equal(np.isfinite(context).all(1).nonzero()[0], ids)
    history = context[ids].reshape(-1, 112, 3).mean(2).astype(float)
    target_index = origin[ids, None] + np.arange(15, 63)
    np.testing.assert_array_equal(target_index[:, 0], d["day"][ids] * 48)
    y = panel[j[ids, None], target_index].reshape(-1, 16, 3).mean(2).astype(float)
    assert np.isfinite(y).all()
    scale = d["scale"][j[ids]].astype("float32").astype(float)
    # First forecast target starts at slot 117 relative to the start of history.
    # There are exactly seven observations for each 90-minute clock slot.
    to_predict = 112 + 5 + np.arange(16)
    indices = to_predict[None] % 16 + 16 * np.arange(7)[:, None]
    assert np.array_equal(np.sort(indices.ravel()), np.arange(112))
    assert ((to_predict - indices) % 16 == 0).all() and (indices < 112).all()
    observations = history[:, indices]
    weekly = history[:, to_predict - 112]
    reference = panel[j[ids, None], target_index - 336].reshape(-1, 16, 3).mean(2)
    np.testing.assert_array_equal(weekly, reference)
    # CRPS of a point mass equals absolute error. The empirical alternative
    # assigns each of the seven observed values a probability of 1/7.
    weights = ((2 * np.arange(7) + 1 - 7) / 7)[None, :, None]
    terms = np.abs(observations - y[:, None]) - weights * np.sort(observations, axis=1)
    empirical = terms.mean(1)
    sample = observations[:64]
    direct = np.abs(sample - y[:64, None]).mean(1)
    direct -= 0.5 * np.abs(sample[:, :, None] - sample[:, None, :]).mean((1, 2))
    np.testing.assert_allclose(direct, empirical[:64], atol=1e-10)
    return {
        "weekly_persistence": 100 * np.abs(weekly - y).mean(1) / scale,
        "same_slot_distribution": 100 * empirical.mean(1) / scale,
    }


def reconstruct(source):
    with np.load(OUT / f"{source}.npz") as f:
        d = {k: f[k] for k in ("day", "j", "g", "x", "origin", "fold", "scale")}
    with np.load(OUT / f"units_{source}_frozen.npz") as f:
        ids = f["ids"]
        frozen = f["values"][:, 0].T.astype(float)
    j = d["j"][ids]
    fold = d["fold"][j]
    groups = d["g"]
    assert len(np.unique(ids)) == len(ids)
    np.testing.assert_array_equal(np.unique(j), np.arange(len(groups)))
    scores = {"frozen": np.repeat(frozen[:, None], len(SEEDS), axis=1)}
    for period, conditions in enumerate([("prefix", "disjoint"), ("full", "contemporary")]):
        train = np.empty((2, len(ids), len(SEEDS), 3))
        for fit in (0, 1):
            for i, seed in enumerate(SEEDS):
                path = OUT / f"units_{source}_tiny_{seed}_{fit}_{period}.npz"
                with np.load(path) as f:
                    np.testing.assert_array_equal(f["ids"], ids)
                    train[fit, :, i] = f["values"][:, 0].T
        # Matching fold for prefix and full. Opposite fold for disjoint and contemporary.
        for other, name in enumerate(conditions):
            scores[name] = train[fold ^ other, np.arange(len(j))]
    assert all(np.isfinite(s).all() for s in scores.values())
    return d["day"][ids], j, groups, scores, seasonal_losses(d, ids)


def estimates(values, day, j, groups, days):
    """Exponential weights on clusters and calendar blocks, paired across all methods."""
    rng = np.random.default_rng(7891)
    groups = np.unique(groups, return_inverse=True)[1]
    period = (day - day.min()) // days
    b = period.max() + 1
    u = rng.exponential(size=(DRAWS, groups.max() + 1))[:, groups]
    u /= u.sum(1, keepdims=True)
    v = rng.exponential(size=(DRAWS, b))
    # Aggregate observations by series and period before multiplying by weights.
    k = j * b + period
    counts = np.bincount(k, minlength=len(groups) * b).reshape(len(groups), b)
    total = np.zeros((len(groups) * b, values.shape[1]))
    np.add.at(total, k, values)
    total = total.reshape(len(groups), b, -1)
    site = total.sum(1) / counts.sum(1, keepdims=True)
    weights = u / (v @ counts.T)
    draws = np.einsum("rs,rb,sbk->rk", weights, v, total, optimize=True)
    return site, draws


def gain(a, b):
    return 100 * (1 - b / a)


def report(source):
    day, j, groups, scores, seasonal = reconstruct(source)
    counts = np.bincount(j)
    rows = []
    summary = []
    panel = {}
    for name, a in scores.items():
        for i, method in enumerate(["direct", "repeated", "original"]):
            panel[name + "_" + method] = a[:, :, i].mean(1)
    panel.update(seasonal)
    names = list(panel)
    values = np.column_stack(list(panel.values()))
    published = pd.read_csv(OUT / f"units_{source}.csv")
    published = published[published.metric == "crps"].set_index(["kind", "arm"])
    for days in (14, 28):
        site, draws = estimates(values, day, j, groups, days)
        all_scores = np.vstack([site.mean(0), draws])
        res = dict(zip(names, all_scores.T, strict=True))

        def append(metric, arm, stat, days=days):
            lo, hi = np.percentile(stat[1:], [2.5, 97.5])
            rows.append(
                dict(
                    source=source,
                    block=days,
                    metric=metric,
                    arm=arm,
                    value=stat[0],
                    low=lo,
                    high=hi,
                )
            )
            return [stat[0], lo, hi]

        gains = {}
        abs_gains = {}
        for arm in scores:
            baseline = res[arm + "_direct"]
            repeated = res[arm + "_repeated"]
            gains[arm] = gain(baseline, repeated)
            abs_gains[arm] = baseline - repeated
            check = append("gain_pct", arm, gains[arm])
            append("difference", arm, abs_gains[arm])
            if days == 14:
                np.testing.assert_allclose(
                    check,
                    published.loc[("gain_repeated", arm), ["estimate", "low", "high"]],
                    atol=1e-8,
                    rtol=0,
                )
                ix = [names.index(arm + "_" + x) for x in ["direct", "repeated"]]
                pair = site[:, ix]
                group_score = np.stack([pair[groups == g].mean(0) for g in np.unique(groups)])
                leave = np.stack([pair[groups != g].mean(0) for g in np.unique(groups)])
                excluded = gain(*leave.T)
                keep = counts >= 28
                assert keep.any()
                seed_wins = []
                for seed in range(len(SEEDS)):
                    z = scores[arm][:, seed, 0] - scores[arm][:, seed, 1]
                    seed_wins.append(int((np.bincount(j, weights=z) > 0).sum()))
                summary.append(
                    dict(
                        source=source,
                        arm=arm,
                        cases=len(j),
                        series=len(site),
                        clusters=len(group_score),
                        shortest=counts.min(),
                        direct=baseline[0],
                        repeated=repeated[0],
                        series_wins=(pair[:, 1] < pair[:, 0]).sum(),
                        cluster_wins=(group_score[:, 1] < group_score[:, 0]).sum(),
                        min_seed_wins=min(seed_wins),
                        max_seed_wins=max(seed_wins),
                        leave_low=excluded.min(),
                        leave_high=excluded.max(),
                        series_at_least_28=keep.sum(),
                        gain_at_least_28=gain(*pair[keep].mean(0)),
                        gain_equal_case=gain(*values[:, ix].mean(0)),
                    )
                )
        for arm in ("disjoint", "prefix", "full", "contemporary"):
            append("shift_pp", arm + "_vs_frozen", gains[arm] - gains["frozen"])
            append("shift_absolute", arm + "_vs_frozen", abs_gains[arm] - abs_gains["frozen"])
            for encoding in ("direct", "repeated"):
                append(
                    "training_gain_" + encoding,
                    arm + "_vs_frozen",
                    gain(res["frozen_" + encoding], res[arm + "_" + encoding]),
                )
        for benchmark in seasonal:
            append("score", benchmark, res[benchmark])
            for arm in ("frozen", "disjoint"):
                for encoding in ("direct", "repeated"):
                    model = arm + "_" + encoding
                    append("gain_vs_" + benchmark, model, gain(res[benchmark], res[model]))
        # Sensitivity to the relative influence of the three training seeds.
        # Reuse the same cluster and calendar draws, then apply one set of
        # exponential seed weights to both encodings in each replicate.
        by_seed = scores["disjoint"][:, :, :2].reshape(len(j), -1)
        p, b = estimates(by_seed, day, j, groups, days)
        b = b.reshape(DRAWS, len(SEEDS), 2)
        np.testing.assert_allclose(
            b.mean(1), np.stack([res["disjoint_direct"][1:], res["disjoint_repeated"][1:]], 1)
        )
        w = np.random.default_rng(94231).exponential(size=(DRAWS, len(SEEDS)))
        w /= w.sum(1, keepdims=True)
        point = p.mean(0).reshape(len(SEEDS), 2).mean(0)
        weighted = np.vstack((point, (b * w[:, :, None]).sum(1)))
        delta = gain(*weighted.T)
        append("gain_seed_weighted", "disjoint", delta)
        append("shift_pp_seed_weighted", "disjoint_vs_frozen", delta - gains["frozen"])
        append(
            "gain_seed_weighted_vs_same_slot_distribution",
            "disjoint_repeated",
            gain(res["same_slot_distribution"], weighted[:, 1]),
        )
    return pd.DataFrame(summary), pd.DataFrame(rows)


if __name__ == "__main__":
    os.umask(0o077)
    counts, checks = zip(*(report(source) for source in ("sense", "uci")), strict=True)
    for name, frames in [("counts", counts), ("effects", checks)]:
        result = pd.concat(frames, ignore_index=True)
        result.to_csv(OUT / f"scale_checks_{name}.csv", index=False)
        if name == "counts":
            print(result.round(3).to_string(index=False))
        else:
            print(
                result.query("arm in ['disjoint', 'disjoint_vs_frozen'] or metric == 'score'")
                .round(3)
                .to_string(index=False)
            )
