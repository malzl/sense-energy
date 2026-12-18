"""Repeat the linkage test under new random draws and model checkpoints."""

import gc
import os
import time
from itertools import permutations

import numpy as np
from event_transfer import BASE, DEST, HUB, score
from profile_events import SOURCES, dataset, summary
from profile_pairing import compressed, donors
from profile_support import predict

PATHS = {
    "chronos2": HUB
    / "models--amazon--chronos-2/snapshots/29ec3766d36d6f73f0696f85560a422f50e8498c",
    "base": BASE,
    "large": HUB
    / "models--amazon--chronos-3-large/snapshots/7145d9f8c5e26d06b13dd03a26cb3276e22be9f6",
}
DERANGEMENTS = np.array([p for p in permutations(range(4)) if all(k != j for k, j in enumerate(p))])
assert DERANGEMENTS.shape == (9, 4)


def reassign(z, seed):
    perm = DERANGEMENTS[np.random.default_rng(seed + 100).integers(9, size=len(z))]
    labels = np.take_along_axis(z, perm, 1)
    assert (labels != z).all() and (np.sort(labels, 1) == np.sort(z, 1)).all()
    return labels


def trial(pipe, src):
    d = dataset(src)
    ids = np.flatnonzero(d["test"])
    y = d["y"][ids]
    loss = {}
    cover = {}
    lev = np.asarray(pipe.quantiles)
    left, right = [np.argmin(abs(lev - p)) for p in (0.1, 0.9)]

    def record(label, data, sel, **kw):
        q, wt = predict(pipe, data, ids, sel, **kw)
        loss[label] = score(q, y, wt)
        cover[label] = ((q[:, :, left] <= y) & (q[:, :, right] >= y)).mean(1)
        print(src, label, round(loss[label].mean(), 4), flush=True)

    record("calendar", d, np.empty((len(ids), 0), int), flag=True)
    for i, seed in enumerate([2631, 2632, 2633]):
        z, _, full = donors(d, ids, seed)
        if i == 0:
            record("average", *compressed(d, ids, full))
        record("true" + str(i), d, z)
        record("wrong" + str(i), d, z, labels=reassign(z, seed))
    for label in ["true", "wrong"]:
        loss[label] = np.mean([loss[label + str(j)] for j in range(3)], axis=0)
        cover[label] = np.mean([cover[label + str(j)] for j in range(3)], axis=0)
    tab = summary(d, ids, loss)
    j = d["j"][ids]
    tab["coverage"] = tab.model.map(
        {k: np.average(v, weights=1 / np.bincount(j)[j]) for k, v in cover.items()}
    )
    return tab


if __name__ == "__main__":
    import torch
    from chronos import Chronos2Pipeline, Chronos3Pipeline

    assert os.environ["CUDA_VISIBLE_DEVICES"] == "0"
    torch.manual_seed(18031)
    torch.set_num_threads(1)
    t = time.monotonic()
    with torch.inference_mode():
        for label, path in PATHS.items():
            print(label, flush=True)
            cls = Chronos2Pipeline if label == "chronos2" else Chronos3Pipeline
            pipe = cls.from_pretrained(str(path), device_map="cuda", dtype=torch.bfloat16)
            pipe.model.eval()
            for src in SOURCES:
                tab = trial(pipe, src)
                tab.to_csv(DEST / (src + "_repeat_" + label + ".csv"), index=False)
                print(label, src, round(time.monotonic() - t, 1), flush=True)
            del pipe
            gc.collect()
            torch.cuda.empty_cache()
