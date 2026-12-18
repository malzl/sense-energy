"""Exploratory effect of overlap on model selection. Earlier data only.

For each matched example, train the complete model or only its output block.
Both versions always get the identical mini-batch stream, not just the same
source or coverage. Also score the original model. Preserve both issue times,
all repetitions and per-assignment results. Only aggregate outputs are saved.
"""

import multiprocessing as mp
import os
import time
from concurrent.futures import ProcessPoolExecutor
from unittest.mock import patch

import numpy as np
import pandas as pd
import torch
from contrast import DOSES, SEEDS, rotations
from experiments import OUT, boot, panel
from exposure import network
from origins import ARMS, score
from trials import bank, make


def prepare(source):
    def development(src, final, raw):
        assert not final
        return panel(src, final=False, raw=True)

    with patch("trials.panel", development):
        d = make(source, False)
    t = d["train"]
    x, ev = bank(d, t)
    j = np.unique(d["series"][t], return_inverse=True)[1]
    result = (x.numpy(), ev.numpy(), d["scale"][t])
    return result, (d["day"][t], j, d["groups"][t])


def run(job):
    source, seed, m, arr = job
    x, ev, scale = arr
    net = network(1)
    if m == "head":
        net.requires_grad_(False)
        net.output_patch_embedding.requires_grad_(True)
    params = [p for p in net.parameters() if p.requires_grad]
    if m == "frozen":
        scores = score(net, torch.from_numpy(ev), scale, [0, 15])[..., 0]
        return source, m, None, scores
    print(source, seed, m, "trainable", sum(v.numel() for v in params), flush=True)
    start = time.monotonic()
    p = rotations(len(x), seed)
    out = np.empty((len(DOSES), len(x), 4, 2))
    for k, index in enumerate(p):
        if k:
            net = network(1)
            if m == "head":
                net.requires_grad_(False)
                net.output_patch_embedding.requires_grad_(True)
            params = [v for v in net.parameters() if v.requires_grad]
        torch.manual_seed(seed + 5000)
        opt = torch.optim.AdamW(params, lr=1e-4, foreach=True)
        a = torch.from_numpy(x[np.arange(len(x)), index])
        for ep in range(1, 17):
            net.train()
            for item in a[torch.randperm(len(a))].split(32):
                opt.zero_grad(set_to_none=True)
                loss = net(context=item[:, :351], target=item[:, 351:]).loss
                assert torch.isfinite(loss)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(params, 1.0)
                opt.step()
            if ep in DOSES:
                val = score(net, torch.from_numpy(ev), scale, [0, 15])[..., 0]
                out[DOSES.index(ep), np.arange(len(x)), index] = val
        print(source, seed, m, k + 1, round(time.monotonic() - start), flush=True)
    return source, m, seed, out


def report(meta, scores):
    day, j, g = meta
    rows = []
    for seed in (*SEEDS, "mean"):
        for i, dose in enumerate(DOSES):

            def values(m, seed=seed, i=i):
                return np.mean([scores[m, k][i] for k in SEEDS if seed in ("mean", k)], axis=0)

            for h, origin in enumerate(("early", "late")):
                full = values("full")[:, :, h]
                head = values("head")[:, :, h]
                common = scores["frozen", None][:, h, None] * np.ones_like(full)
                matrix, labels = [], []
                for name, arr in (
                    ("full", full),
                    ("head", head),
                    ("frozen", common),
                    ("full-head", full - head),
                    ("full-frozen", full - common),
                    ("head-frozen", head - common),
                ):
                    for k, arm in enumerate(ARMS):
                        matrix.append(arr[:, k])
                        labels.append((name, arm))
                    for key, a, b in [
                        ("early_shift", 1, 0),
                        ("late_shift", 3, 2),
                        ("same_labels", 1, 3),
                    ]:
                        matrix.append(arr[:, a] - arr[:, b])
                        labels.append((name, key))
                    matrix.append(arr[:, 1] - arr[:, 0] - arr[:, 3] + arr[:, 2])
                    labels.append((name, "interaction"))
                s, b = boot(np.stack(matrix, axis=1), day, j, g, draws=3999, seed=6379)
                lo, hi = np.percentile(b, [2.5, 97.5], axis=0)
                for k, (method, arm) in enumerate(labels):
                    rows.append(
                        dict(
                            seed=seed,
                            dose=dose,
                            origin=origin,
                            method=method,
                            arm=arm,
                            mean=s[:, k].mean(),
                            low=lo[k],
                            high=hi[k],
                            cases=len(day),
                            dates=len(np.unique(day)),
                            series=len(s),
                            groups=len(np.unique(g)),
                            negative_series=(s[:, k] < 0).sum(),
                        )
                    )
    return pd.DataFrame(rows)


if __name__ == "__main__":
    torch.set_num_threads(1)
    data = {s: prepare(s) for s in ("sense", "uci")}
    dest = OUT / "model_selection"
    dest.mkdir(exist_ok=True, parents=True)
    jobs = [(s, SEEDS[0], "frozen", data[s][0]) for s in data]
    jobs.extend((s, k, m, data[s][0]) for k in SEEDS for s in data for m in ("full", "head"))
    res = {s: {} for s in data}
    with ProcessPoolExecutor(
        max_workers=int(os.getenv("COMPARISON_JOBS", "4")), mp_context=mp.get_context("spawn")
    ) as workers:
        for s, m, k, z in workers.map(run, jobs):
            res[s][m, k] = z
            if len(res[s]) == 7:
                result = report(data[s][1], res[s])
                result.to_csv(dest / f"{s}.csv", index=False, float_format="%.12g")
                print("Verified", s, len(result), flush=True)
