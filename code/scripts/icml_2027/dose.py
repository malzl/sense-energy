"""Fixed training budget. Rotate exposure counts and hold out entire organisations."""

import argparse
import copy
import time

import numpy as np
import pandas as pd
import torch
from exposure import MEASURES, OUT, SHIFTS, assign, boot, evaluate, network, samples

DOSES = [0, 1, 4, 16]


def splits(g, seed):
    rng = np.random.default_rng(seed)
    groups, cnt = np.unique(g, return_counts=True)
    order = np.argsort(-cnt + rng.random(len(cnt)))
    side = np.zeros(len(groups), int)
    size = [0, 0]
    for k in order:
        pick = int(np.argmin(size))
        size[pick] += int(cnt[k])
        side[k] = pick
    folds = side[np.searchsorted(groups, g)]
    assert not set(g[folds == 0]) & set(g[folds == 1])
    return folds


def run(net, x, scale, g, seed, lr):
    exact = x[:, list(SHIFTS).index("exact")]
    prior = x[:, list(SHIFTS).index("prior")]
    before = evaluate(net, exact, scale)
    results = np.empty((len(DOSES), len(x), len(MEASURES)))
    other = np.empty((len(DOSES), len(x), len(MEASURES)))
    start = time.monotonic()
    fold = splits(g, seed)
    steps = int(np.ceil(max(np.bincount(fold)) / 32))
    for f in [0, 1]:
        idx = np.flatnonzero(fold == f)
        out = np.flatnonzero(fold != f)
        plan = assign(len(idx), len(DOSES), seed + f)
        ranks = np.random.default_rng(seed + f + 2).random((16, len(idx))).argsort(axis=0)
        for r, rotation in enumerate(plan):
            take = ranks < np.array(DOSES)[rotation][None, :]
            assert np.array_equal(take.sum(0), np.array(DOSES)[rotation])
            torch.manual_seed(seed + f)
            local = copy.deepcopy(net)
            opt = torch.optim.AdamW(local.parameters(), lr=lr, foreach=True)
            local.train()
            for ep in range(16):
                a = torch.where(torch.from_numpy(take[ep])[:, None], exact[idx], prior[idx])
                for b in a[torch.randperm(len(a))].tensor_split(steps):
                    opt.zero_grad(set_to_none=True)
                    loss = local(context=b[:, :336], target=b[:, 336:]).loss
                    assert torch.isfinite(loss)
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(local.parameters(), 1.0)
                    opt.step()
            v = evaluate(local, exact, scale)
            results[rotation, idx] = v[idx]
            other[r, out] = v[out]
            print(
                "partition",
                f,
                "rotation",
                r + 1,
                "seconds",
                round(time.monotonic() - start),
                flush=True,
            )
            del local, opt
    return np.concatenate([results, other.mean(0, keepdims=True), before[None]], axis=0)


def report(src, day, j, g, score, seed, lr):
    names = ["prior", "once", "four", "sixteen", "other_groups", "frozen"]
    rows = []
    values = score.transpose(1, 0, 2)
    site, rep = boot(values.reshape(len(day), -1), day, j, g, draws=2000, block=28)
    site = site.reshape(-1, len(names), len(MEASURES))
    rep = rep.reshape(-1, len(names), len(MEASURES))
    mean = site.mean(0)
    for ref in ["prior", "other_groups", "frozen"]:
        pos = names.index(ref)
        lo, hi = np.percentile(
            100 * (1 - rep / rep[:, pos : pos + 1].clip(min=1e-10)), [2.5, 97.5], axis=0
        )
        for k, arm in enumerate(names):
            for i, metric in enumerate(MEASURES):
                rows.append(
                    dict(
                        source=src,
                        seed=seed,
                        lr=lr,
                        arm=arm,
                        reference=ref,
                        metric=metric,
                        cases=len(day),
                        sites=len(site),
                        clusters=len(set(g)),
                        dates=len(set(day)),
                        avg=mean[k, i],
                        baseline=mean[pos, i],
                        gain=100 * (1 - mean[k, i] / max(1e-10, mean[pos, i])),
                        low=lo[k, i],
                        high=hi[k, i],
                        wins=(site[:, k, i] < site[:, pos, i]).sum(),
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
    scores = run(net, x, scale, g, args.seed, args.lr)
    a = report(args.source, day, j, g, scores, args.seed, args.lr)
    OUT.mkdir(exist_ok=True, parents=True)
    a.to_csv(OUT / f"fixed_{args.source}_{args.seed}_{args.lr}.csv", index=False)
    print(
        a[(a.metric == "crps") & (a.reference == "prior")][
            ["arm", "avg", "gain", "low", "high", "wins"]
        ]
        .round(4)
        .to_string(index=False),
        flush=True,
    )


if __name__ == "__main__":
    main()
