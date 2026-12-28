"""Chronological selection and refitting of duration and gap specialists.

Run after validation_history.py on prepared half-hourly arrays. The select
stage uses no test arrays. The refit stage reads the selected configurations
and reports conditional paired intervals for each CRPS against history.
Only aggregate scores and selected configurations are saved.
"""

import argparse
import multiprocessing as mp
import os
import time
from itertools import product

if __name__ == "__main__":
    for var in (
        "OMP_NUM_THREADS",
        "MKL_NUM_THREADS",
        "OPENBLAS_NUM_THREADS",
        "NUMEXPR_NUM_THREADS",
    ):
        os.environ[var] = "1"
    os.environ["SPANS_SLOTS"] = "48"

import numpy as np
import pandas as pd
import torch
from data import LOCAL, OUT, load
from fit import block, build_targets
from peak_spans import STEP, B, H, T, gap
from score import FOUR, band, path_summary, span_cdf, summarize
from temporal_selection import EPOCHS, SEEDS, WEIGHTS, fit_indices, split

PANELS = ("nhs", "electricity", "redset")
TARGETS = {"length": "duration", "survival": "gap"}
FLOOR = 0.1
WIDTH = 48


def setup():
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)


def output(task, name):
    return OUT / f"temporal_specialists_{name}_{task}.csv"


def indices(task):
    meta, tr, va = split(task)
    final = fit_indices(task, meta)
    if task in ("electricity", "redset"):
        expected = np.flatnonzero(meta.day.to_numpy() < meta.day.max())
    else:
        expected = np.arange(len(meta))
    np.testing.assert_array_equal(expected, final)
    start = np.unique(meta.day)[4 * meta.day.nunique() // 5]
    np.testing.assert_array_equal(va, final[meta.day.to_numpy()[final] >= start])
    assert meta.day.iloc[tr].max() + 2 <= meta.day.iloc[va].min()
    return meta, tr, va, final


def baseline(task, kind, part, indices):
    """Same histories, target transformation and CRPS convention as score.py."""
    if kind == "length":
        target = span_cdf(load(task, part, "label")[indices])
    else:
        target = band(gap(load(task, part, "y")[indices], FOUR))
    if part == "test":
        with np.load(LOCAL / task / "ranks.npz") as cached:
            history = cached["dur" if kind == "length" else f"s{FOUR}"][indices]
    else:
        y = load(task, part, "daily")[indices]
        if kind == "length":
            history = np.concatenate(
                [path_summary(y[i : i + 256])[0] for i in range(0, len(y), 256)]
            )
        else:
            g = gap(y, FOUR)
            history = np.stack([np.clip(g / STEP - b, 0, 1).mean(1) for b in range(B)], axis=1)
    assert history.shape == target.shape
    return history, target


def forecast(net, x, kind):
    net.eval()
    with torch.inference_mode():
        if kind == "length":
            probabilities = torch.cat([net(z).exp() for z in x.split(256)]).numpy()
            np.testing.assert_allclose(probabilities.sum(2), 1, atol=1e-6)
            return probabilities[:, :, :-1].cumsum(2)
        p = torch.cat([net(z, True) for z in x.split(256)]).numpy()
        four = p.reshape(-1, B, H, T)[:, :, FOUR - 1, : T - FOUR + 1]
        return np.sort(four, axis=1)[:, ::-1]


def crps(kind, pred, target):
    assert pred.shape == target.shape and np.isfinite(pred).all()
    loss = pred * pred - 2 * pred * target + target
    if kind == "length":
        assert np.min(np.diff(pred, axis=2)) >= -1e-6
        return (24 / T) * loss.sum(2).mean(1)
    assert np.max(np.diff(pred, axis=1)) <= 1e-6
    return 100 * STEP * loss.sum(1).mean(1)


def mean_by_series(values, groups):
    return pd.Series(values).groupby(groups).mean().mean()


def worker(job):
    task, kind, seed, chosen = job
    torch.manual_seed(seed)
    start = time.monotonic()
    meta, train, valid, final = indices(task)
    selecting = chosen is None
    fit_rows = train if selecting else final
    x = torch.from_numpy(load(task, "train", "x")[fit_rows])
    labels = build_targets(load(task, "train", "label")[fit_rows], kind)
    mu = x.mean((0, 2), keepdims=True)
    sd = x.std((0, 2), keepdims=True).clamp(min=FLOOR)
    x = ((x - mu) / sd).clamp(-6, 6)
    net = block(kind, x.shape[1])
    assert net.encoder[0].out_channels == WIDTH and T == 48
    opt = torch.optim.AdamW(net.parameters(), lr=0.003, weight_decay=0.002)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(opt, EPOCHS[-1], eta_min=0.0004)
    rows = []
    if selecting:
        history, target = baseline(task, kind, "train", valid)
        groups = meta.iloc[valid].j.to_numpy()
        xv = torch.from_numpy(load(task, "train", "x")[valid])
        xv = ((xv - mu) / sd).clamp(-6, 6)
    epochs = EPOCHS[-1] if selecting else chosen[0]
    for epoch in range(1, epochs + 1):
        net.train()
        for ii in torch.randperm(len(x)).split(256):
            if kind == "length":
                obj = -(net(x[ii]) * labels[ii]).sum(2).mean()
            else:
                obj = torch.nn.functional.binary_cross_entropy_with_logits(
                    net(x[ii], "logits"), labels[ii]
                )
            assert torch.isfinite(obj)
            opt.zero_grad()
            obj.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            opt.step()
        scheduler.step()
        if epoch in EPOCHS:
            print(task, kind, seed, epoch, round(time.monotonic() - start, 1), flush=True)
        if selecting and epoch in EPOCHS:
            pred = forecast(net, xv, kind)
            for weight in WEIGHTS:
                score = crps(kind, (1 - weight) * history + weight * pred, target)
                rows.append(
                    dict(
                        task=task,
                        method=kind,
                        metric=TARGETS[kind],
                        seed=seed,
                        epoch=epoch,
                        weight=weight,
                        crps=mean_by_series(score, groups),
                    )
                )
    if selecting:
        return rows
    weight = chosen[1]
    test = torch.from_numpy(load(task, "test", "x"))
    pred = forecast(net, ((test - mu) / sd).clamp(-6, 6), kind)
    hist, target = baseline(task, kind, "test", slice(None))
    scores = crps(kind, (1 - weight) * hist + weight * pred, target)
    return task, kind, seed, scores, crps(kind, hist, target)


def choose(task, rows):
    grid = pd.DataFrame(rows)
    keys = ["task", "method", "metric", "epoch", "weight"]
    assert len(grid) == len(TARGETS) * len(EPOCHS) * len(WEIGHTS) * len(SEEDS)
    assert not grid.duplicated(keys + ["seed"]).any()
    assert grid.task.eq(task).all() and np.isfinite(grid.crps).all()
    for kind in TARGETS:
        history = grid[(grid.method == kind) & (grid.weight == 0)]
        assert np.ptp(history.crps.to_numpy()) < 1e-10
    best = (
        grid.groupby(keys, as_index=False)
        .crps.mean()
        .sort_values(["method", "crps", "weight", "epoch"])
        .drop_duplicates("method")
        .copy()
    )
    meta, tr, va, final = indices(task)
    best["training"] = len(tr)
    best["embargo"] = len(final) - len(tr) - len(va)
    best["excluded"] = len(meta) - len(final)
    best["refit"] = len(final)
    best["validation"] = len(va)
    best["series"] = meta.iloc[va].j.nunique()
    best["dates"] = meta.iloc[va].day.nunique()
    best["width"] = WIDTH
    best["floor"] = FLOOR
    grid.sort_values(keys + ["seed"]).to_csv(output(task, "grid"), index=False)
    best.to_csv(output(task, "choice"), index=False)
    print(best.to_string(index=False), flush=True)


def select(tasks, pool):
    collected = {task: [] for task in tasks}
    jobs = [(t, k, s, None) for s, t, k in product(SEEDS, tasks, TARGETS)]
    jobs.sort(key=lambda job: job[0] == "redset")
    for rows in pool.imap_unordered(worker, jobs):
        collected[rows[0]["task"]].extend(rows)
    for task, rows in collected.items():
        choose(task, rows)


def compare(task, results, rules):
    """Compare fitted specialists to history using the same paired weights."""
    meta = pd.read_csv(LOCAL / task / "test" / "index.csv")
    val = {"history": {}}
    seed_rows = []
    for kind, metric in TARGETS.items():
        runs = [r for r in results if r[0] == task and r[1] == kind]
        assert {r[2] for r in runs} == set(SEEDS) and len(runs) == len(SEEDS)
        runs.sort(key=lambda r: SEEDS.index(r[2]))
        val["history"][metric] = runs[0][4]
        val[kind] = {metric: np.mean([r[3] for r in runs], axis=0)}
        epoch, weight = rules[task, kind]
        for _, _, seed, score, history in runs:
            np.testing.assert_array_equal(history, runs[0][4])
            if weight == 0:
                np.testing.assert_array_equal(score, history)
            seed_rows.append(
                dict(
                    task=task,
                    method=kind,
                    metric=metric,
                    seed=seed,
                    epoch=epoch,
                    weight=weight,
                    crps=mean_by_series(score, meta.j.to_numpy()),
                )
            )
    seeds = pd.DataFrame(seed_rows)
    test = summarize(meta, val).assign(task=task)
    assert len(test) == 4 and test.ref.eq("history").all()
    reference = pd.read_csv(OUT / f"{task}_{task}_100_413-103-1709.csv")
    baseline_summary = reference.query("method == 'history' and ref == 'history'").set_index(
        "metric"
    )
    for kind, metric in TARGETS.items():
        sub = test[test.metric == metric].set_index("method")
        observed = sub.loc["history", "mean"]
        np.testing.assert_allclose(
            observed, baseline_summary.loc[metric, "mean"], atol=1e-10, rtol=0
        )
        fitted = sub.loc[kind, "mean"]
        np.testing.assert_allclose(fitted - observed, sub.loc[kind, "diff"], atol=1e-10, rtol=0)
        np.testing.assert_allclose(
            fitted, seeds.loc[seeds.method == kind, "crps"].mean(), atol=1e-10, rtol=0
        )
    seeds.to_csv(output(task, "seeds"), index=False)
    test.to_csv(output(task, "test"), index=False)
    print(test.to_string(index=False), flush=True)


def refit(tasks, pool):
    # Freeze all choices from the validation files before reading any test profiles.
    rules = {}
    for task in tasks:
        _, _, _, final = indices(task)
        choice = pd.read_csv(output(task, "choice"))
        assert choice.task.eq(task).all() and set(choice.method) == set(TARGETS)
        assert len(choice) == len(TARGETS)
        for row in choice.itertuples():
            assert row.metric == TARGETS[row.method] and row.refit == len(final)
            assert row.width == WIDTH and row.floor == FLOOR
            assert row.epoch in EPOCHS and row.weight in WEIGHTS
            rules[task, row.method] = int(row.epoch), float(row.weight)
    jobs = [(t, k, s, rules[t, k]) for s, t, k in product(SEEDS, tasks, TARGETS)]
    jobs.sort(key=lambda job: -len(indices(job[0])[3]) * job[3][0])
    results = list(pool.imap_unordered(worker, jobs))
    for task in tasks:
        compare(task, results, rules)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("stage", choices=("select", "refit"))
    ap.add_argument("task", nargs="+", choices=PANELS)
    ap.add_argument("--jobs", type=int, default=2, choices=range(1, 6))
    args = ap.parse_args()
    assert len(set(args.task)) == len(args.task)
    with mp.get_context("spawn").Pool(args.jobs, initializer=setup) as pool:
        if args.stage == "select":
            select(args.task, pool)
        else:
            refit(args.task, pool)
