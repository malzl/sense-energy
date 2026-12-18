"""Whole-model comparisons with a fixed training budget on the development samples."""

import argparse
import multiprocessing as mp
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd
import torch
from experiments import OUT, boot, panel
from exposure import SHIFTS, network, samples
from origins import expand, score

SEEDS = (1091, 2003, 3121)
POLICIES = [("early", v) for v in ("prior", "once", "four", "sparse", "all")] + [
    (h, v)
    for h in ("late", "contiguous")
    for v in (("prior", "sparse", "all") if h == "late" else ("prior", "sparse"))
]


def schedule(series):
    rng = np.random.default_rng(1289)
    focal = np.zeros(len(series), dtype=bool)
    for j in np.unique(series):
        focal[rng.choice(np.flatnonzero(series == j))] = True
    order = rng.random((16, len(series))).argsort(axis=0)
    chosen = {
        k: order < d
        for k, d in zip(["prior", "once", "four", "sparse", "all"], [0, 1, 4, 16, 16], strict=True)
    }
    for v in ("once", "four", "sparse"):
        chosen[v][:, ~focal] = False
    assert chosen["all"].all() and not chosen["prior"].any()
    assert (chosen["sparse"].sum(0) == 16 * focal).all()
    return focal, chosen


def example(raw, when):
    a = expand(raw, 15 if when == "late" else 0)
    if when == "contiguous":
        a[:, 351:] = raw[:, 336:]
    assert torch.isfinite(a[:, 351:]).sum(1).eq(63 if when == "contiguous" else 48).all()
    return a


def fit(job):
    src, seed, when, policy, subset = job
    start = time.monotonic()
    net = network(1)
    torch.manual_seed(seed)
    raw, earlier, scale, times = subset
    x, p = torch.from_numpy(raw), torch.from_numpy(earlier)
    exposed, prior = example(x, when), example(p, when)
    opt = torch.optim.AdamW(net.parameters(), lr=1e-4, foreach=True)
    net.train()
    for use in times[policy]:
        dataset = torch.where(torch.as_tensor(use)[:, None], exposed, prior)
        for a in dataset[torch.randperm(len(x))].split(32):
            opt.zero_grad(set_to_none=True)
            loss = net(context=a[:, :351], target=a[:, 351:]).loss
            assert torch.isfinite(loss)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1)
            opt.step()
    vals = score(net, x, scale, [0, 15])[:, :, 0]
    print(src, seed, when, policy, round(time.monotonic() - start), flush=True)
    return src, seed, when, policy, vals


def prepare(src):
    with patch("exposure.panel", lambda s: panel(s, final=False, raw=True)):
        day, j, group, x, scale = samples(src)
    assert len(day) == {"sense": 595, "uci": 768}[src]
    mask, times = schedule(j)
    z = x[:, list(SHIFTS).index("exact")].contiguous()
    p = x[:, list(SHIFTS).index("prior")].contiguous()
    return (day, j, group, mask), (z.numpy(), p.numpy(), scale, times)


def summaries(meta, results):
    day, j, group, focal = meta
    rows = []
    for seed in (*SEEDS, "mean"):
        for name, take in [("focal", focal), ("all", np.ones(len(j), bool))]:
            mask = j[take]
            mat = []
            for h, pol in POLICIES:
                v = np.stack([results[k, h, pol] for k in SEEDS if seed in (k, "mean")]).mean(0)
                mat.append(v[take])
            a = np.stack(mat, 1)
            site, draws = boot(
                a.reshape(len(mask), -1), day[take], mask, group[take], draws=2000, block=28
            )
            site = site.reshape(len(site), -1, 2)
            b = draws.reshape(len(draws), -1, 2)
            r = site[:, :, 0] - site[:, :, 1]
            rb = b[:, :, 0] - b[:, :, 1]
            for k, (h, pol) in enumerate(POLICIES):
                ref = POLICIES.index((h, "prior"))
                row = dict(
                    seed=seed,
                    sample=name,
                    origin=h,
                    policy=pol,
                    n=int(take.sum()),
                    positive=int((r[:, k] > 0).sum()),
                    early=site[:, k, 0].mean(),
                    late=site[:, k, 1].mean(),
                )
                for tag, obs, w in [
                    ("revision", r[:, k], rb[:, k]),
                    ("difference", r[:, ref] - r[:, k], rb[:, ref] - rb[:, k]),
                ]:
                    low, high = np.percentile(w, [2.5, 97.5])
                    row.update({tag: obs.mean(), tag + "_low": low, tag + "_high": high})
                rows.append(row)
    return pd.DataFrame(rows)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--jobs", type=int, default=3)
    p.add_argument("--out", type=Path, default=OUT)
    p.add_argument("--sources", nargs="+", default=["sense", "uci"], choices=["sense", "uci"])
    args = p.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    torch.set_num_threads(1)
    data = {s: prepare(s) for s in args.sources}
    done = {s: {} for s in data}
    jobs = [
        (s, seed, when, policy, data[s][1])
        for seed in SEEDS
        for when, policy in POLICIES
        for s in data
    ]
    print("Fits", len(jobs), flush=True)
    with ProcessPoolExecutor(max_workers=args.jobs, mp_context=mp.get_context("spawn")) as workers:
        for s, seed, h, pol, a in workers.map(fit, jobs):
            done[s][seed, h, pol] = a
            if len(done[s]) == len(POLICIES) * len(SEEDS):
                frame = summaries(data[s][0], done[s])
                frame.to_csv(args.out / f"sparse_{s}.csv", index=False, float_format="%.12g")


if __name__ == "__main__":
    main()
