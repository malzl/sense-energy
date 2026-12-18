"""Vary the number of forecast origins while fixing each supervised reading and dose."""

import argparse
import copy
import time

import numpy as np
import pandas as pd
import torch
from experiments import boot
from exposure import OUT, SHIFTS, assign, network, samples
from origins import expand, score

NAMES = ["prior_fixed", "exact_fixed", "prior_random", "exact_random", "prior_all", "exact_all"]


def schedule(n, seed):
    rng = np.random.default_rng(seed)
    random = rng.integers(16, size=n)
    all_leads = rng.random((16, n)).argsort(axis=0)
    return np.stack((np.zeros((16, n), int), np.tile(random, (16, 1)), all_leads), axis=2)


def run(net, x, scale, seed, lr):
    ex = x[:, list(SHIFTS).index("exact")]
    past = x[:, list(SHIFTS).index("prior")]
    bank = torch.stack(
        [torch.stack([expand(v, i) for i in range(16)], dim=1) for v in [past, ex]], dim=1
    )
    n = len(x)
    plan = assign(n, 6, seed)
    leads = schedule(n, seed + 1)
    results = np.empty((2, n, 6, 2, 4))
    t0 = time.monotonic()
    for r, rotation in enumerate(plan):
        torch.manual_seed(seed)
        local = copy.deepcopy(net)
        opt = torch.optim.AdamW(local.parameters(), lr=lr, foreach=True)
        for ep in range(16):
            chosen = leads[ep, np.arange(n), rotation // 2]
            a = bank[np.arange(n), rotation % 2, chosen]
            local.train()
            for b in a[torch.randperm(n)].split(32):
                opt.zero_grad(set_to_none=True)
                loss = local(context=b[:, :351], target=b[:, 351:]).loss
                assert torch.isfinite(loss)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(local.parameters(), 1.0)
                opt.step()
            if ep in [3, 15]:
                v = score(local, ex, scale, [0, 15])
                results[int(ep == 15), np.arange(n), rotation] = v
        print("origins per target", r + 1, round(time.monotonic() - t0), flush=True)
        del local, opt
    return results


def report(day, j, g, raw):
    rows = []
    for step, scores in zip([4, 16], raw, strict=True):
        site, b = boot(scores.reshape(len(day), -1), day, j, g, draws=2000, block=28)
        site = site.reshape(-1, *scores.shape[1:])
        b = b.reshape(-1, *scores.shape[1:])
        mean = site.mean(0)
        for i, k in ((1, 0), (3, 2), (5, 4), (1, 3), (1, 5), (5, 3), (0, 4)):
            for h, o in enumerate([0, 15]):
                for m, metric in enumerate(["crps", "mae", "coverage", "width"]):
                    v, d = mean[i, h, m], mean[k, h, m]
                    low, high = np.percentile(
                        100 * (1 - b[:, i, h, m] / b[:, k, h, m]), [2.5, 97.5]
                    )
                    rows.append(
                        dict(
                            dose=step,
                            arm=NAMES[i],
                            ref=NAMES[k],
                            metric=metric,
                            origin=o,
                            avg=v,
                            baseline=d,
                            gain=100 * (1 - v / d),
                            low=low,
                            high=high,
                            wins=(site[:, i, h, m] < site[:, k, h, m]).sum(),
                        )
                    )
    return pd.DataFrame(rows)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", choices=["sense", "uci"], default="sense")
    parser.add_argument("--lr", type=float, default=0.0001)
    parser.add_argument("--seed", type=int, default=103)
    parser.add_argument("--threads", type=int, default=3)
    args = parser.parse_args()
    day, j, g, x, scale = samples(args.source)
    net = network(args.threads)
    r = run(net, x, scale, args.seed, args.lr)
    a = report(day, j, g, r)
    OUT.mkdir(exist_ok=True, parents=True)
    tag = f"{args.source}_{args.seed}_{args.lr}"
    a.to_csv(OUT / f"crops_{tag}.csv", index=False)
    print(a[(a.metric == "crps") & (a.dose == 16)].round(3).to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
