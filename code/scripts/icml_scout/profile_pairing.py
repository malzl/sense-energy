"""Preserve both sets of trajectories exactly, while changing which belong together."""

import os
import time

import numpy as np
from event_transfer import BASE, DEST, score
from profile_events import SOURCES, dataset, summary
from profile_layout import pool_score
from profile_support import folds, predict


def donors(d, ids, seed=2284):
    rng = np.random.default_rng(seed)
    fold = folds(d)
    selected, nearest, full = [], [], []
    for i in ids:
        past = np.flatnonzero((d["i"] < d["i"][i]) & (fold != fold[i]))
        day = rng.choice(np.unique(d["i"][past]))
        allowed = past[d["i"][past] == day]
        assert len(allowed) >= 4 and (d["g"][allowed] != d["g"][i]).all()
        dist = ((d["profile"][allowed] - d["profile"][i]) ** 2).mean(1)
        selected.append(rng.choice(allowed, 4, replace=False))
        nearest.append(rng.permutation(allowed[dist.argsort()[:4]]))
        full.append(past)
    return np.array(selected), np.array(nearest), full


def compressed(d, ids, selections):
    # All normalised weeks already start on Monday. Each example averages
    # the same rows for the ordinary week and the completed holiday.
    extra = {}
    for key in ["x", "y"]:
        extra[key] = np.concatenate([d[key], np.array([d[key][s].mean(0) for s in selections])])
    times = np.array([d["i"][s].max() for s in selections])
    assert (times < d["i"][ids]).all()
    extra["i"] = np.r_[d["i"], times]
    return {**d, **extra}, (len(d["i"]) + np.arange(len(ids)))[:, None]


def trial(pipe, src):
    d = dataset(src)
    ids = np.flatnonzero(d["test"])
    z, h, allpast = donors(d, ids)
    y = d["y"][ids]
    loss = {}
    levels = np.asarray(pipe.quantiles)
    tails = [np.argmin(abs(levels - z0)) for z0 in (0.1, 0.9)]
    cover = {}

    def evaluate(name, data, idx, **kwargs):
        q, wt = predict(pipe, data, ids, idx, **kwargs)
        loss[name] = score(q, y, wt)
        cover[name] = ((q[:, :, tails[0]] <= y) & (y <= q[:, :, tails[1]])).mean(1)
        print(src, name, round(loss[name].mean(), 4), flush=True)
        return q, wt

    evaluate("calendar", d, np.empty((len(ids), 0), int), flag=True)
    for name, p in [("random", z), ("matched", h)]:
        assert (np.diff(np.sort(d["j"][p], 1), axis=1) > 0).all()
        assert (np.diff(d["i"][p], axis=1) == 0).all()
        correct, wt = evaluate(name, d, p)
        # Each reassignment is a derangement, every wrong pair appears exactly once.
        wrong = []
        labels = []
        for r in range(1, 4):
            q, _ = evaluate(name + f"_shift{r}", d, p, labels=np.roll(p, r, axis=1))
            wrong.append(q)
            labels.append(name + f"_shift{r}")
        loss[name + "_reassigned"] = np.stack([loss[s] for s in labels]).mean(0)
        cover[name + "_reassigned"] = np.stack([cover[s] for s in labels]).mean(0)
        loss[name + "_reassigned_mix"] = pool_score(np.stack(wrong, 1), y, wt)
        loss[name + "_symmetric"] = pool_score(np.stack([correct, *wrong], 1), y, wt)
        evaluate(name + "_mean", *compressed(d, ids, p))
    evaluate("all_past_mean", *compressed(d, ids, allpast))
    result = summary(d, ids, loss)
    j = d["j"][ids]
    result["coverage"] = result.model.map(
        {k: np.average(v, weights=1 / np.bincount(j)[j]) for k, v in cover.items()}
    )
    return result


if __name__ == "__main__":
    import torch
    from chronos import Chronos3Pipeline

    assert os.environ["CUDA_VISIBLE_DEVICES"] == "0"
    torch.manual_seed(18031)
    torch.set_num_threads(1)
    pipe = Chronos3Pipeline.from_pretrained(str(BASE), device_map="cuda", dtype=torch.bfloat16)
    pipe.model.eval()
    t = time.monotonic()
    with torch.inference_mode():
        for src in SOURCES:
            tab = trial(pipe, src)
            tab.to_csv(DEST / (src + "_pairing.csv"), index=False)
            print(src, round(time.monotonic() - t, 1), flush=True)
