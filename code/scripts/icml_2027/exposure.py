"""Randomized crossover of the position of a shared sequence in the training loss.

Use only the public frozen model from the specified revision. Train in memory,
discard weights and predictions, and write paired aggregate comparisons only.
"""

import argparse
import copy
import hashlib
import os
import time
from pathlib import Path

os.environ.update(
    HF_HUB_OFFLINE="1", HF_HUB_DISABLE_TELEMETRY="1", HF_HUB_DISABLE_PROGRESS_BARS="1"
)
import numpy as np
import pandas as pd
import torch
from experiments import OUT, boot, member_crps, panel, valid

BOLT = Path(os.environ.get("BOLT_TINY", "/tmp/sense-icml27-bolt"))
REVISION = "b2a474ce261ca45f27a2113e01fc731cf34f9095"
DIGEST = {
    "config.json": "278f0086733031635fb1c861cb01c1bad6477420c7fcb19381a2993e335785e0",
    "model.safetensors": "75068728d376d2bec670379eeef4bfb4d24c0cfe24d957451f8d19b447030a32",
}
SHIFTS = {
    "prior": -399,
    "earlier": -63,
    "exact": 0,
    "one": 1,
    "fifteen": 15,
    "patch": 16,
    "context": 63,
}
MEASURES = ["crps", "pinball", "mae", "coverage", "width", "crps_first", "crps_last"]


def network(threads):
    torch.set_num_threads(threads)
    from chronos.chronos_bolt import ChronosBoltModelForForecasting

    for name, val in DIGEST.items():
        with (BOLT / name).open("rb") as f:
            assert hashlib.file_digest(f, "sha256").hexdigest() == val
    net = ChronosBoltModelForForecasting.from_pretrained(str(BOLT), local_files_only=True)
    assert sum(p.numel() for p in net.parameters()) == 8652672
    return net


def samples(source, shifts=SHIFTS):
    dates, y, trust, active, first = panel(source)
    n, m, h = y.shape
    assert h == 48
    days = np.arange(dates.get_loc(first) + 7, len(dates) - 2, 28)
    assert min(np.diff(days)) * h > max(shifts.values()) - min(shifts.values()) + 399
    cases = []
    for j in range(m):
        allowed = valid(y[:, j], active)
        for t in days[allowed[days]]:
            cases.append((t, j))
    day, j = np.array(sorted(cases)).T
    scale = np.nanmean(y[: dates.get_loc(first) - 1], axis=(0, 2))
    assert np.all(scale > 0)
    a = y.transpose(1, 0, 2).reshape(m, -1)
    ptr = day * 48 - 15
    keys = list(shifts)
    ix = ptr[:, None, None] + np.array(list(shifts.values()))[None, :, None] + np.arange(-336, 63)
    assert ix.min() >= 0 and ix.max() < a.shape[1]
    bank = a[j[:, None, None], ix]
    complete = np.isfinite(bank[:, :, 336:]).all((1, 2)) & (
        np.isfinite(bank[:, :, :336]).sum(-1) >= 269
    ).all(-1)
    print(
        source,
        "sampled",
        len(day),
        "matched",
        complete.sum(),
        "sites",
        len(set(j[complete])),
        "groups",
        len(set(trust[j[complete]])),
        "dates",
        len(set(day[complete])),
        flush=True,
    )
    day, j = day[complete], j[complete]
    bank = bank[complete]
    assert np.allclose(bank[:, keys.index("exact"), -48:], y[day, j])
    # Each series gets a unique numeric position after the common history filter.
    ids = np.unique(j, return_inverse=True)[1]
    return day, ids, trust[j], torch.tensor(bank, dtype=torch.float32), scale[j]


def assign(n, k, seed):
    # Each case receives every exposure exactly once. Each model sees the same number
    # of examples and all site/date pairs, with roughly equal counts per exposure.
    rng = np.random.default_rng(seed)
    plan = np.empty((k, n), int)
    for i in range(0, n, k):
        p = rng.permutation(k)
        q = rng.permutation(k)
        r = rng.permutation(k)
        plan[:, i : i + k] = r[(p[:, None] + q[None, : min(k, n - i)]) % k]
    assert np.all(np.sort(plan, axis=0) == np.arange(k)[:, None])
    return plan


@torch.inference_mode()
def evaluate(net, x, scale):
    net.eval()
    q = (
        torch.cat([net(context=b[:, :336]).quantile_preds[:, :, 15:63] for b in x.split(64)])
        .numpy()
        .astype(float)
    )
    obs = x[:, -48:].numpy().astype(float)
    assert np.isfinite(q).all() and np.isfinite(obs).all()
    # Discrete predictive distribution with midpoint-bin masses implied by .1,...,.9.
    # Replicating both endpoints once more than inner atoms gives masses .15,.10,...,.15.
    draws = np.repeat(q, [3, 2, 2, 2, 2, 2, 2, 2, 3], axis=1)
    score = member_crps(draws, obs) / scale[:, None]
    e = obs[:, None] - q
    ql = 2 * np.maximum(
        e * np.arange(1, 10)[None, :, None] / 10, e * (np.arange(1, 10)[None, :, None] / 10 - 1)
    )
    v = np.stack(
        [
            score.mean(1),
            ql.mean((1, 2)) / scale,
            abs(e[:, 4]).mean(1) / scale,
            ((obs >= q[:, 0]) & (obs <= q[:, -1])).mean(1),
            (q[:, -1] - q[:, 0]).mean(1) / scale,
            score[:, :24].mean(1),
            score[:, 24:].mean(1),
        ],
        axis=-1,
    )
    return v


def run(net, x, scale, plan, doses, seed, lr, batch=32):
    test = x[:, list(SHIFTS).index("exact")]
    before = evaluate(net, test, scale)
    results = np.empty((len(doses), len(SHIFTS), len(x), len(MEASURES)))
    start = time.monotonic()
    for r, rotation in enumerate(plan):
        torch.manual_seed(seed)
        local = copy.deepcopy(net)
        opt = torch.optim.AdamW(local.parameters(), lr=lr, foreach=True)
        a = x[torch.arange(len(x)), torch.tensor(rotation)]
        for ep in range(1, max(doses) + 1):
            local.train()
            for b in a[torch.randperm(len(x))].split(batch):
                opt.zero_grad(set_to_none=True)
                loss = local(context=b[:, :336], target=b[:, 336:]).loss
                assert torch.isfinite(loss)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(local.parameters(), 1.0)
                opt.step()
            if ep in doses:
                v = evaluate(local, test, scale)
                results[doses.index(ep), rotation, np.arange(len(a))] = v
        print("rotation", r + 1, "seconds", round(time.monotonic() - start), flush=True)
        del local, opt
    return before, results


def report(source, day, j, g, before, results, doses, seed, lr):
    n = len(day)
    names = list(SHIFTS) + ["frozen"]
    rows = []
    for d, step in enumerate(doses):
        values = np.concatenate((results[d], before[None])).transpose(1, 0, 2)
        site, rep = boot(values.reshape(n, -1), day, j, g, draws=2000, block=28)
        site = site.reshape(-1, len(names), len(MEASURES))
        rep = rep.reshape(-1, len(names), len(MEASURES))
        mean = site.mean(0)
        for ref in ["prior", "earlier", "exact", "context", "frozen"]:
            pos = names.index(ref)
            lo, hi = np.percentile(
                100 * (1 - rep / rep[:, pos : pos + 1].clip(min=1e-10)), [2.5, 97.5], axis=0
            )
            for k, arm in enumerate(names):
                for i, metric in enumerate(MEASURES):
                    rows.append(
                        dict(
                            source=source,
                            seed=seed,
                            lr=lr,
                            dose=step,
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
    parser.add_argument("--source", choices=["sense", "uci", "entsoe/30T"], default="sense")
    parser.add_argument("--lr", type=float, default=0.0001)
    parser.add_argument("--seed", type=int, default=103)
    parser.add_argument("--threads", type=int, default=3)
    parser.add_argument("--doses", type=int, nargs="+", default=[1, 4, 16])
    args = parser.parse_args()
    day, j, g, x, scale = samples(args.source)
    net = network(args.threads)
    plan = assign(len(day), len(SHIFTS), args.seed)
    before, results = run(net, x, scale, plan, args.doses, args.seed, args.lr)
    a = report(args.source, day, j, g, before, results, args.doses, args.seed, args.lr)
    OUT.mkdir(exist_ok=True, parents=True)
    a.to_csv(OUT / f"exposure_{args.source.split('/')[0]}_{args.seed}_{args.lr}.csv", index=False)
    print(
        a[(a.metric == "crps") & (a.reference == "prior")][
            ["dose", "arm", "avg", "gain", "low", "high", "wins"]
        ]
        .round(4)
        .to_string(index=False),
        flush=True,
    )


if __name__ == "__main__":
    main()
