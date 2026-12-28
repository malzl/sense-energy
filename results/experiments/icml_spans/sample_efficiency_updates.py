"""Check sensitivity to the number of Redset updates with the same labels.

Run after sample_efficiency.py redset. Each epoch uses every selected profile
once, in as many batches as a full epoch in fit.py. Changing the batch size
also changes gradient noise, so this is not an isolated effect of step count.
"""

from math import ceil
from pathlib import Path
from tempfile import TemporaryDirectory

import fit
import numpy as np
import pandas as pd
import score
import torch
from data import LOCAL, OUT, load
from peak_spans import B
from sample_efficiency import MODELS, contrast, evaluate

PANEL = "redset"


def train(kind, seed, fraction):
    torch.manual_seed(seed)
    x = load(PANEL, "train", "x")
    y = load(PANEL, "train", "label")
    batches = ceil(len(x) / 256)
    n = len(x) * fraction // 100
    selected = np.sort(np.random.default_rng(42).permutation(len(x))[:n])
    x = torch.from_numpy(x[selected])
    y = fit.build_targets(y[selected], kind)
    mu = x.mean((0, 2), keepdims=True)
    sd = x.std((0, 2), keepdims=True).clamp(min=0.1)
    x = ((x - mu) / sd).clamp(-6, 6)
    net = fit.block(kind, x.shape[1])
    opt = torch.optim.AdamW(net.parameters(), lr=0.003, weight_decay=0.002)
    epochs = 15
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs, eta_min=0.0004)
    for _ in range(epochs):
        for ii in torch.randperm(n).tensor_split(batches):
            if kind == "nested":
                z, h = net.distribution(x[ii], False)
                loss = (z - (h * y[ii]).sum((1, 2))).mean() / B
            elif kind in ("value", "survival"):
                loss = torch.nn.functional.binary_cross_entropy_with_logits(
                    net(x[ii], "logits"), y[ii]
                )
            else:
                loss = -(net(x[ii]) * y[ii]).sum(2).mean()
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            opt.step()
        sched.step()
    assert torch.isfinite(loss)
    torch.save(
        dict(net=net.state_dict(), mu=mu, sd=sd), fit.model_file(PANEL, kind, seed, fraction)
    )


def main():
    meta = pd.read_csv(LOCAL / PANEL / "test" / "index.csv")
    scores, seed_scores = [], []
    with TemporaryDirectory(dir=LOCAL) as tmp:
        # Only the checkpoint location changes. The arrays and the historical
        # forecasts come from the original directory throughout.
        fit.LOCAL = Path(tmp)
        try:
            (fit.LOCAL / PANEL).mkdir()
            for frac in (10, 30):
                for seed in score.SEEDS:
                    for kind in MODELS:
                        train(kind, seed, frac)
                result, seeds = evaluate(PANEL, frac)
                seed_scores.append(seeds.assign(fraction=frac))
                for ref in ("history", "value", "value_mix", "separate", "separate_mix"):
                    subset = (
                        result
                        if ref == "history"
                        else {name: result[name] for name in (ref, "nested", "nested_mix")}
                    )
                    scores.append(contrast(meta, subset, ref).assign(fraction=frac))
        finally:
            fit.LOCAL = LOCAL
    pd.concat(scores).to_csv(OUT / "sample_efficiency_redset_updates.csv", index=False)
    pd.concat(seed_scores).to_csv(OUT / "sample_efficiency_redset_updates_seeds.csv", index=False)


if __name__ == "__main__":
    torch.set_num_threads(3)
    torch.set_num_interop_threads(1)
    main()
