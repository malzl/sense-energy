"""Paired comparisons on the original archived PathFM observations.

Run from the study root with --paths <archive> and one or more task names.
Use --controls-only to verify published controls without reading validation
choices, refits or selected results. Only the main run writes aggregate CSVs.
The archived samples and native PathFM weights stay fixed throughout.
"""

import argparse
import os
from pathlib import Path

os.environ["SPANS_SLOTS"] = "48"

import budget
import numpy as np
import pandas as pd
from budget_paths import path_inputs
from data import LOCAL, OUT, ROOT, load
from fit import predict
from peak_spans import STEP, B, H, T, gap, recover
from score import FOUR, K, band, policy, span_cdf
from temporal_selection import SEEDS, configure, mix, values
from temporal_test import restore
from trajectory_metrics import duration

# Observations, series, series clusters, 14-day blocks, distinct target days.
COUNTS = {
    "nhs": (1540, 77, 18, 23, 306),
    "electricity": (1280, 64, 64, 27, 350),
    "redset": (1866, 63, 63, 3, 30),
}
TRAJECTORY = {
    "history": "whole_day",
    "other": "levels",
    "hist_mix": "levels_half",
    "pathfm": "pathfm",
    "pathfm_mix": "pathfm_half",
    "pathfm_ranks": "pathfm_ranks",
    "pathfm_ranks_mix": "pathfm_ranks_half",
    "original_nested": "nested_three",
    "original_nested_mix": "nested_three_half",
}


def paired(task, meta, results):
    """Match the original trust/series clusters and saved date blocks.

    Each fitted decision is scored before averaging across training seeds.
    For each metric, share the same 3,999 weights across all methods.
    """
    ids, j = np.unique(meta.j, return_inverse=True)
    c = pd.factorize(meta.groupby("j").cluster.first().reindex(ids))[0]
    b = pd.factorize(meta.b, sort=True)[0]
    nb, ns = int(b.max()) + 1, len(ids)

    def totals(v):
        return np.bincount(b * ns + j, weights=v, minlength=nb * ns).reshape(nb, ns)

    counts = totals(None)
    t = np.random.default_rng(413).exponential(size=(3999, nb))
    w = np.random.default_rng(1324).exponential(size=(3999, c.max() + 1))[:, c]
    coef = (w / w.sum(1, keepdims=True)) / (t @ counts)
    estimates = {}
    for method, metrics in results.items():
        estimates[method] = {}
        for metric, x in metrics.items():
            assert np.isfinite(x).all()
            z = totals(x)
            estimates[method][metric] = (z.sum(0) / counts.sum(0), ((t @ z) * coef).sum(1))

    refs = [
        "history",
        "pathfm",
        "pathfm_mix",
        "pathfm_ranks_mix",
        "original_nested_mix",
        "nested",
        "alternative",
    ]
    rows = []
    for method, metrics in estimates.items():
        controls = [r for r in refs if r in estimates]
        if method in ("direct", "separate"):
            controls.append(f"original_{method}_mix")
        for ref in controls:
            for metric, (mean, draws) in metrics.items():
                if metric not in estimates[ref]:
                    continue
                baseline, paired_draws = estimates[ref][metric]
                delta = mean - baseline
                low, high = np.quantile(draws - paired_draws, [0.025, 0.975])
                rows.append(
                    dict(
                        task=task,
                        method=method,
                        ref=ref,
                        metric=metric,
                        mean=mean.mean(),
                        ref_mean=baseline.mean(),
                        diff=delta.mean(),
                        low=low,
                        high=high,
                        positive=(delta > 0).sum(),
                        negative=(delta < 0).sum(),
                        N=len(meta),
                        series=ns,
                        clusters=c.max() + 1,
                        blocks=nb,
                        block_days=14,
                        days=meta.day.nunique(),
                    )
                )
    return pd.DataFrame(rows)


def verify(task, table):
    """Test historical and archived PathFM scores, original model scores and paired intervals."""
    published = ROOT.parent / "icml_trajectories"
    old = pd.read_csv(published / ("pathfm.csv" if task == "nhs" else f"{task}.csv"))
    primary = old.set_index(["method", "ref", "metric"])
    joint = pd.read_csv(OUT / f"{task}_budget_matched.csv").set_index(["method", "metric"])
    checked = 0
    for row in table.itertuples():
        if row.ref not in ("history", "original_nested_mix"):
            continue
        if row.method in TRAJECTORY and row.metric in ("duration", "gap", "nine", "four"):
            key = (TRAJECTORY[row.method], TRAJECTORY[row.ref], row.metric)
            target = primary.loc[key]
            np.testing.assert_allclose(
                [row.mean, row.diff, row.low, row.high],
                [target["mean"], target["diff"], target.low, target.high],
                rtol=0,
                atol=1e-5,
                err_msg=str(key),
            )
            checked += 1
        if row.ref == "original_nested_mix" and row.metric in ("joint", "joint_0", "joint_5"):
            if row.method not in TRAJECTORY and not row.method.startswith("original_"):
                continue
            name = row.method.removeprefix("original_").replace("direct", "value")
            key = ("alt" if name == "other" else name, row.metric)
            target = joint.loc[key]
            # The original cost table subtracts each method from the original nested mixture.
            np.testing.assert_allclose(
                [row.mean, row.diff, row.low, row.high],
                [target["mean"], -target.difference, -target.high, -target.low],
                rtol=0,
                atol=1e-5,
                err_msg=str(key),
            )
            checked += 1
    assert checked == 2 * len(TRAJECTORY) * 4 + (len(TRAJECTORY) + 4) * 3
    print(task, checked, "matched means and paired intervals reproduced", flush=True)


def evaluate(task, root, controls_only):
    # path_inputs recreates the exact stratified day selection, annual
    # scaling and rank transfer before clipping any negative native paths.
    idx, paths = path_inputs(task, root)
    meta = pd.read_csv(LOCAL / task / "test/index.csv").iloc[idx].reset_index(drop=True)
    assert len(set(idx)) == len(idx) and not meta.duplicated(["j", "day"]).any()
    assert (
        len(meta),
        meta.j.nunique(),
        meta.cluster.nunique(),
        meta.b.nunique(),
        meta.day.nunique(),
    ) == COUNTS[task]
    if task == "redset":
        np.testing.assert_array_equal(idx, np.arange(len(meta)))
    else:
        assert (meta.groupby("j").size() == 20).all()

    raw = load(task, "test", "y")[idx]
    x = load(task, "test", "x")[idx]
    hist = load(task, "test", "daily")[idx]
    alt = load(task, "test", "alt")[idx]
    truth = values(raw)
    reward = budget.reductions(raw)
    true_duration = duration(raw[:, None, :])
    true_gap = band(gap(raw, FOUR))
    np.testing.assert_allclose(
        true_duration, span_cdf(load(task, "test", "label")[idx]), atol=2e-6, rtol=0
    )

    def survival(v):
        return np.diff(v[FOUR] * np.arange(1, B + 1)[None, :, None], axis=1, prepend=0.0)

    def assess(v, fc, surv):
        r = policy(v, truth)
        if fc is not None:
            r["duration"] = (24 / T) * (fc * fc - 2 * fc * true_duration + true_duration).sum(
                2
            ).mean(1)
        if surv is not None:
            assert np.diff(surv, axis=1).max() < 2e-5
            r["gap"] = 100 * STEP * (surv * surv - 2 * surv * true_gap + true_gap).sum(1).mean(1)
        pred = [
            d * np.clip(v[k][:, d // 5 - 1], 0, 1)
            for k, d in zip(budget.WIDTH, budget.POWER, strict=True)
        ]
        fees = budget.evaluate(pred, reward)
        for key in ("joint", "joint_0", "joint_5", "two_0", "four_0", "independent_costs"):
            r[key] = fees[key]
        return r

    h, hd = values(hist), duration(hist)
    hg = survival(h)

    def combined(v, fc, surv, weight):
        def blend(old, new):
            return None if new is None else (1 - weight) * old + weight * new

        return assess(mix(h, v, weight), blend(hd, fc), blend(hg, surv))

    out = {"history": assess(h, hd, hg)}
    for method, draws in {"other": alt, **paths}.items():
        v, fc = values(draws), duration(draws)
        out[method] = assess(v, fc, survival(v))
        key = "hist_mix" if method == "other" else method + "_mix"
        out[key] = combined(v, fc, survival(v), 0.5)

    # Reconstruct the original three fits and their 50:50 mixtures as controls.
    def score_fit(name, row=None):
        rows = []
        uncombined = []
        for seed in SEEDS:
            if row is None:
                kind = "value" if name == "direct" else name
                z = predict(task, kind, seed, 100, x)
                if name == "direct":
                    p = None
                    v = {
                        k: z.reshape(-1, B, H, T)[:, :, k - 1, : T - k + 1].astype(float) for k in K
                    }
                else:
                    v, p = {k: recover(z, k) for k in K}, z
                weight = 0.5
            else:
                v, p = restore(task, row, seed, x)
                weight = row.weight
            fc = span_cdf(p) if p is not None else None
            # A direct estimate has no span distribution. Separate spans
            # give duration probabilities but need not define a gap law.
            surv = survival(v) if name == "nested" else None
            if row is None:
                uncombined.append(assess(v, fc, surv))
            rows.append(combined(v, fc, surv, weight))
        if row is None:
            out[f"original_{name}"] = budget.average(uncombined)
            out[f"original_{name}_mix"] = budget.average(rows)
        else:
            out[name] = budget.average(rows)

    for name in ("nested", "separate", "direct"):
        score_fit(name)
    if not controls_only:
        rules = pd.read_csv(OUT / f"validation_choice_{task}.csv")
        assert rules.task.eq(task).all() and len(rules) == 4
        assert set(rules.method) == {"nested", "direct", "separate", "alternative"}
        for row in rules.itertuples():
            if row.method == "alternative":
                other = values(alt)
                out[row.method] = combined(other, duration(alt), survival(other), row.weight)
            else:
                score_fit(row.method, row)
    table = paired(task, meta, out)
    verify(task, table)
    if not controls_only:
        table.to_csv(OUT / f"selected_paths_{task}.csv", index=False)
    show = table.query('ref=="history"').pivot(index="method", columns="metric", values="mean")
    print(show[["duration", "gap", "nine", "joint"]].round(5).to_string(), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--paths", type=Path, required=True, help="directory of archived draws")
    parser.add_argument(
        "--controls-only", action="store_true", help="verify the original results only"
    )
    parser.add_argument("tasks", nargs="+", choices=tuple(COUNTS))
    options = parser.parse_args()
    configure()
    for task in options.tasks:
        evaluate(task, options.paths, options.controls_only)
