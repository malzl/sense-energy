"""Fit on the complete list of eligible SENSE days. Keep the 2,000 update budget.

The evaluation sample is independent of the model, scores and draw counts. A
training case which was never sampled can still appear in adjacent histories.
"""

import numpy as np
import torch
from data import OUT, dataset
from pilot import clock, fit2, load2, save, score, setup


def select(d):
    rng = np.random.default_rng(312238)
    ix = []
    for f, budget in enumerate((96, 16, 32)):
        for j in np.unique(d["site"]):
            loc = np.flatnonzero((d["site"] == j) & (d["fold"] == f))
            ix.extend(rng.choice(loc, min(len(loc), budget), replace=False))
    ix = np.asarray(ix)
    assert len(np.unique(ix)) == len(ix)
    sub = {k: (v[ix] if isinstance(v, np.ndarray) else v) for k, v in d.items()}
    sub["n"] = int((sub["fold"] == 0).sum())
    return sub, ix[: sub["n"]]


def main():
    setup()
    clock()
    dest = OUT / "dose_daily.npz"
    if dest.exists():
        return
    torch.cuda.set_per_process_memory_fraction(0.115)
    d = dataset("dense", 21)
    sub, ix = select(d)
    print("Eligible", np.bincount(d["fold"]), "scored", np.bincount(sub["fold"]), flush=True)
    base = load2()
    model, counts = fit2(base, d, "full", "12")
    scores = score(model, sub, ["12", "1", "13", "2"], bs=64)
    save(dest, sub, counts[ix], scores, all_counts=np.bincount(counts))
    print(dest.name, "done", flush=True)


if __name__ == "__main__":
    main()
