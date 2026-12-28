"""Chronological 2x2 comparison. Only aggregate outputs are persisted."""

import os, sys, time, itertools
from pathlib import Path
import numpy as np
import pandas as pd
from multiprocessing import get_context

HERE = Path(__file__).resolve().parent
S = HERE.parents[1]
sys.path.insert(0, str(S))
task = sys.argv[1]
os.environ["SPANS_SLOTS"] = str(np.load(S / "local" / task / "train/y.npy", mmap_mode="r").shape[1])
import torch
import temporal_selection as sel
from temporal_selection import (
    split,
    fit_indices,
    load,
    encoder,
    prediction,
    values,
    mix,
    measure,
    SEEDS,
    EPOCHS,
    WEIGHTS,
    T,
    H,
    B as B,
    LOCAL,
)
from peak_spans import gap
from fit import build_targets
from score import policy, K
from temporal_test import restore, comparisons
import budget

OUT = HERE / task
OUT.mkdir(exist_ok=True)
WIDTH = 24
FLOOR = 0.1
inputs = ["compact", "augmented"]
targets = ["separate", "value"]
jobs = list(itertools.product(inputs, targets, SEEDS))
start = time.monotonic()


def transform(ensemble):
    # q is the largest attainable reduction with H periods, capped at D.
    # A time t is inside the span at s iff both sides (inclusive of t)
    # contain a reading above M-s. Integrate over s up to q.
    q = np.minimum(0.20, gap(ensemble, H).max(-1, keepdims=True))
    g = ensemble.max(-1, keepdims=True) - ensemble
    left = np.minimum.accumulate(g, axis=-1)
    right = np.minimum.accumulate(g[..., ::-1], axis=-1)[..., ::-1]
    return np.maximum(q - np.maximum(left, right), 0.0)


def make(part, idx):
    # All shared features below are functions of calendar and exact spans only.
    meta = pd.read_csv(LOCAL / task / part / "index.csv").iloc[idx].reset_index(drop=True)
    y = load(task, part, "y")[idx]
    paths = load(task, part, "daily")[idx]
    compressed = transform(paths)
    for k in K:
        np.testing.assert_allclose(
            np.minimum(gap(paths, k), 0.2), gap(compressed, k), atol=2e-14, rtol=0.0
        )
    h = values(compressed)
    truth = values(y)
    # A channel per ensemble member plus invariant moments. The two
    # architectures have equal dimensions. Only the extra raw channels vary.
    t = np.arange(T)[None, None, :] * 2 * np.pi / T
    calendar = np.broadcast_to(
        np.concatenate([op(f * t) for f in (1, 2, 3) for op in (np.sin, np.cos)], 1), (len(y), 6, T)
    )
    week = np.broadcast_to(np.eye(7)[meta.week.to_numpy(dtype=int)][:, :, None], (len(y), 7, T))
    features = [calendar, week, compressed * 5]
    for v in [compressed * 5, (compressed > 0).astype(float)]:
        features.extend([v.mean(1, keepdims=True), v.std(1, keepdims=True)])
    for d in [0.05, 0.10, 0.20]:
        x = np.maximum(compressed - compressed.max(-1, keepdims=True) + d, 0.0) * (
            compressed.max(-1, keepdims=True) >= d
        )
        features.append(x.mean(1, keepdims=True) / d)
    extras = np.concatenate(
        [paths, paths.mean(1, keepdims=True), paths.std(1, keepdims=True)], 1
    ).astype("float32")
    shared = np.concatenate(features, axis=1).astype("float32")
    features = {
        "compact": torch.from_numpy(np.concatenate([shared, np.zeros_like(extras)], 1)),
        "augmented": torch.from_numpy(np.concatenate([shared, extras], 1)),
    }
    return meta, features, h, truth, y


def learn(job):
    inp, loss, seed = job
    torch.manual_seed(seed)
    train_x = xt[inp]
    mean = train_x.mean((0, 2), keepdims=True)
    sd = train_x.std((0, 2), keepdims=True).clamp(min=FLOOR)
    x = ((train_x - mean) / sd).clamp(-6, 6)
    labels = labels_by_loss[loss]
    net = encoder(loss, WIDTH, x.shape[1])
    opt = torch.optim.AdamW(net.parameters(), lr=0.003, weight_decay=0.002)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, EPOCHS[-1], eta_min=0.0004)
    rows = []
    rule = choice.get((inp, loss))
    epochs = int(rule.epoch) if rule is not None else EPOCHS[-1]
    for epoch in range(1, 1 + epochs):
        net.train()
        for ii in torch.randperm(len(x)).split(256):
            if loss == "separate":
                obj = -(labels[ii] * net(x[ii])).sum(2).mean()
            else:
                obj = torch.nn.functional.binary_cross_entropy_with_logits(
                    net(x[ii], "logits"), labels[ii]
                )
            assert torch.isfinite(obj)
            opt.zero_grad()
            obj.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            opt.step()
        sched.step()
        if rule is not None and (epoch % 5 == 0 or epoch == epochs):
            print(task, job, "refit", epoch, round(time.monotonic() - start), flush=True)
        if epoch in EPOCHS and (rule is None or epoch == epochs):
            pred, _ = prediction(net, ((xe[inp] - mean) / sd).clamp(-6, 6), loss)
            if rule is None:
                for w in WEIGHTS:
                    rows.append(
                        dict(
                            task=task,
                            input=inp,
                            loss=loss,
                            seed=seed,
                            epoch=epoch,
                            weight=w,
                            use=measure(me, he, pred, te, w),
                        )
                    )
            else:
                return (inp, loss, seed, assess(mix(he, pred, rule.weight)), assess(pred))
            print(task, job, epoch, "time", round(time.monotonic() - start), flush=True)
    return rows


def assess(pred):
    sc = policy(pred, te)
    yhat = [d * pred[k][:, d // 5 - 1] for k, d in zip(budget.WIDTH, budget.POWER)]
    b = budget.evaluate(yhat, realised)
    for k in ["joint", "joint_0", "joint_5"]:
        sc[k] = b[k]
    sc["mse"] = np.stack(
        [np.square(pred[k][:, [0, 1, 3]] - te[k][:, [0, 1, 3]]).mean((1, 2)) for k in K]
    ).mean(0)
    return sc


def average(scores):
    return {k: np.stack([r[k] for r in scores]).mean(0) for k in scores[0]}


def run(jobs):
    with get_context("fork").Pool(min(len(jobs), int(sys.argv[2]))) as p:
        return list(p.imap_unordered(learn, jobs))


if __name__ == "__main__":
    sel.configure()
    meta, tr, va = split(task)
    choice = {}
    modes = ["select", "refit"]
    if "--refit" in sys.argv:
        win = pd.read_csv(OUT / "selected.csv")
        choice = {(r.input, r.loss): r for r in win.itertuples()}
        assert len(choice) == 4
        modes = ["refit"]
    for mode in modes:
        idx = tr if mode == "select" else fit_indices(task, meta)
        mt, xt, _, _, _ = make("train", idx)
        labels_by_loss = {k: build_targets(load(task, "train", "label")[idx], k) for k in targets}
        if mode == "select":
            me, xe, he, te, ye = make("train", va)
            print(task, mode, len(idx), len(me), round(time.monotonic() - start), flush=True)
            out = pd.DataFrame(sum(run(jobs), [])).sort_values(
                ["input", "loss", "epoch", "weight", "seed"]
            )
            out.to_csv(OUT / "validation.csv", index=False)
            summary = out.groupby(["input", "loss", "epoch", "weight"], as_index=False).use.mean()
            win = summary.sort_values(
                ["use", "epoch", "weight"], ascending=[False, True, True]
            ).drop_duplicates(["input", "loss"])
            win.to_csv(OUT / "selected.csv", index=False)
            print(win, flush=True)
            choice = {(r.input, r.loss): r for r in win.itertuples()}
            # Add the network-only predictions at the same selected checkpoints.
            del xt, xe, labels_by_loss, he, te
        else:
            assert len(choice) == 4
            nt = len(load(task, "test", "y"))
            me, xe, he, te, ye = make("test", np.arange(nt))
            realised = budget.reductions(ye)
            print(task, mode, len(idx), len(me), round(time.monotonic() - start), flush=True)
            trial = run(jobs)
            results = {"history": assess(he)}
            seedrows = []
            for inp, loss in choice:
                name = inp + "_" + loss
                group = sorted([row for row in trial if row[:2] == (inp, loss)], key=lambda x: x[2])
                assert len(group) == len(SEEDS)
                for pos, key in [(3, name), (4, name + "_alone")]:
                    results[key] = average([row[pos] for row in group])
                    for r in group:
                        seedrows.append(
                            dict(
                                model=key,
                                seed=r[2],
                                **{
                                    k: pd.Series(v).groupby(me.j).mean().mean()
                                    for k, v in r[pos].items()
                                },
                            )
                        )
            pd.DataFrame(seedrows).to_csv(OUT / "seeds.csv", index=False)
            # Original models use the broader 54-channel features, including uncompressed information.
            orig = pd.read_csv(S / "review_rerun/tables" / ("validation_choice_" + task + ".csv"))
            xfull = load(task, "test", "x")
            for rule in orig.itertuples():
                if rule.method == "alternative":
                    results[rule.method] = assess(
                        mix(he, values(load(task, "test", "alt")), rule.weight)
                    )
                    continue
                prev = []
                for seed in SEEDS:
                    v, _ = restore(task, rule, seed, xfull)
                    prev.append(assess(mix(he, v, rule.weight)))
                results[rule.method] = average(prev)
            df = comparisons(task, me, results, 14)
            # Further paired comparisons between the four matched models.
            for ref in list(choice):
                name = "_".join(ref)
                for suffix in ["", "_alone"]:
                    sub = {
                        k: v for k, v in results.items() if k.startswith(("compact", "augmented"))
                    }
                    nm = name + suffix
                    sub["fixed"] = sub.pop(nm)
                    part = comparisons(task, me, sub, 14)
                    part = part[part.method != "fixed"].copy()
                    part["ref"] = nm
                    df = pd.concat([df, part], ignore_index=True)
            earlier = (
                pd.read_csv(S / "review_rerun/tables/selected_overview.csv")
                .query("task==@task")
                .set_index("method")
            )
            for r in df.query("ref=='history' and metric=='nine'").itertuples():
                if r.method in earlier.index:
                    assert abs(r.mean - earlier.loc[r.method, "nine"]) < 1e-6, (
                        r.method,
                        r.mean,
                        earlier.loc[r.method, "nine"],
                    )
            df.to_csv(OUT / "test.csv", index=False)
            print(
                df.query("ref=='history' and metric=='nine'")[
                    ["method", "mean", "diff", "low", "high"]
                ].to_string(index=False),
                flush=True,
            )
    print("finished", task, round(time.monotonic() - start), flush=True)
