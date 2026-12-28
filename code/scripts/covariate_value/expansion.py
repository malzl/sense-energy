"""Chronos-2 training with the documented schedules. Limit compute by reducing evaluation arms only.
Fit records and sampler are unchanged for 12. Matched comparisons use two known
future rows per case, and isolate the omitted one with a separate attention group.
"""

import gc
import sys
import time
from unittest.mock import patch

import numpy as np
import torch
from chronos.chronos2.dataset import Chronos2Dataset
from data import OUT, dataset
from direct import masks, subsample
from pilot import clock, fit2, load2, save, score, setup


def run(tasks):
    setup()
    # Entire job uses at most 4.55 GiB of torch allocations.
    torch.cuda.set_per_process_memory_fraction(0.115)
    base = load2()
    last = None
    for task in tasks:
        clock()
        source, seed, recipe, kind, cap = task.split(":")
        dest = OUT / f"{source}_{seed}_c2pair_{recipe}_12_{kind}_steps_default_{cap}.npz"
        if dest.exists():
            continue
        if last != (source, seed, cap):
            d = subsample(dataset(source, int(seed)), int(cap))
            last = (source, seed, cap)
        n = d["n"]
        print(
            time.strftime("%FT%TZ", time.gmtime()),
            dest.name,
            "start",
            np.bincount(d["fold"]),
            flush=True,
        )
        started = time.monotonic()
        if kind == "zero":
            model = base.model
            counts = np.zeros(n, dtype=int)
            mask = np.zeros((n, 2), dtype=bool)
        else:
            mask = masks(d, 2, kind)
            orig = Chronos2Dataset._build_batch

            def batch(self, indices, orig=orig, mask=mask):
                b = orig(self, indices)
                group = b["group_ids"].reshape(-1, 3)
                assert (group[:, 0:1] == group).all()
                g = group[:, 0:1] * 3
                delta = torch.from_numpy(~mask[indices]).long() * torch.tensor([1, 2])
                group[:, 1:] = g + delta
                group[:, 0:1] = g
                return b

            with patch.object(Chronos2Dataset, "_build_batch", batch):
                model, counts = fit2(base, d, recipe, "12")
        if kind in ("11", "zero"):
            arms = ["12", "1", "2", "13", "17", "15"]
        elif kind == "mask":
            arms = ["12", "1", "2"]
        elif kind in ("r30", "r50"):
            arms = ["12", "1", "2", "13"]
        else:
            arms = ["".join(c for c, b in zip("12", kind, strict=True) if b == "1")]
        scores = score(model, d, arms, bs=64)
        save(dest, d, counts, scores, mask=mask)
        print(
            dest.name,
            "done",
            round(time.monotonic() - started, 1),
            "s",
            "peak GB",
            round(torch.cuda.max_memory_reserved() / 1e9, 2),
            flush=True,
        )
        del model
        gc.collect()
        torch.cuda.empty_cache()


if __name__ == "__main__":
    run(sys.argv[1:])
