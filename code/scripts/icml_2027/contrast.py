"""Independent per-example randomized crossover and out-of-group assessment.

All weights and individual losses are in memory. Only aggregate tabulations
are retained. Each network sees a single example for every scheduled pair.
"""

import copy
import time

import numpy as np
import pandas as pd
import torch
from experiments import boot
from origins import ARMS, score
from trials import bank

SEEDS = (137, 269, 521)
SHUFFLE = 3701
DOSES = (1, 4, 16)
METRICS = ("crps", "mae", "coverage", "width")


def rotations(n, seed):
    # Independent random permutations per trial. Never balance between cases:
    # this leaves every other assignment independent of the focal assignment.
    p = np.random.default_rng(seed).random((4, n)).argsort(axis=0)
    assert np.all(np.sort(p, axis=0) == np.arange(4)[:, None])
    return p


def fit(net, data, seed, doses=DOSES, lr=0.0001):
    chosen = data["train"]
    other = data["transfer"]
    b, evalx = bank(data, chosen)
    p = rotations(len(b), seed)
    xother = torch.tensor(data["x"][other], dtype=torch.float32)
    result = np.empty((len(doses), len(b), 4, 2, 4))
    held = []
    t = time.monotonic()
    for r, idx in enumerate(p):
        torch.manual_seed(SHUFFLE)
        model = copy.deepcopy(net)
        opt = torch.optim.AdamW(model.parameters(), lr=lr, foreach=True)
        a = b[torch.arange(len(b)), torch.tensor(idx)]
        for ep in range(1, max(doses) + 1):
            model.train()
            for item in a[torch.randperm(len(a))].split(32):
                opt.zero_grad(set_to_none=True)
                loss = model(context=item[:, :351], target=item[:, 351:]).loss
                if not torch.isfinite(loss):
                    raise ValueError("Nonfinite loss")
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
            if ep in doses:
                z = score(model, evalx, data["scale"][chosen], [0, 15])
                result[doses.index(ep), np.arange(len(b)), idx] = z
        if other.any():
            held.append(score(model, xother, data["scale"][other], [0, 15]))
        del opt, model
        print("plan", seed, "rotation", r + 1, "seconds", round(time.monotonic() - t), flush=True)
    return result, np.mean(held, axis=0) if held else np.empty((0, 2, 4))


def inference(data, take, array, block=14):
    j = np.unique(data["series"][take], return_inverse=True)[1]
    group = data["groups"][take]
    day = data["day"][take]
    a, b = boot(array.reshape(len(day), -1), day, j, group, draws=3999, seed=6379, block=block)
    site = a.reshape((-1, *array.shape[1:]))
    rep = b.reshape((-1, *array.shape[1:]))
    group_per_site = np.array([group[j == k][0] for k in range(len(site))])
    bygroup = np.stack([site[group_per_site == k].mean(axis=0) for k in sorted(set(group))])
    return site, bygroup, rep


def effects(z):
    # R > 0 means the later issue improves precision. C compares the
    # reduction in this improvement at the two training origins.
    early = z[..., 0, :]
    late = z[..., 1, :]
    r = early - late
    v = {f"revision_{name}": r[:, k] for k, name in enumerate(ARMS)}
    v["early_advantage"] = early[:, 0] - early[:, 1]
    v["early_advantage_later"] = late[:, 0] - late[:, 1]
    v["late_advantage"] = late[:, 2] - late[:, 3]
    v["late_advantage_earlier"] = early[:, 2] - early[:, 3]
    v["early_difference"] = r[:, 0] - r[:, 1]
    v["late_difference"] = r[:, 2] - r[:, 3]
    v["interaction"] = v["early_difference"] - v["late_difference"]
    v["exact_difference"] = r[:, 3] - r[:, 1]
    for k, name in enumerate(ARMS):
        v[name + "_early_score"] = early[:, k]
        v[name + "_late_score"] = late[:, k]
    return v


def summarize(data, arr, seed, doses=DOSES):
    t = data["train"]
    rows = []
    for d, values in zip(doses, arr, strict=True):
        site, group, rep = inference(data, t, values)
        observed, groups, reps = map(effects, (site, group, rep))
        for name, val in observed.items():
            lo, hi = np.percentile(reps[name], [2.5, 97.5], axis=0)
            for i, metric in enumerate(METRICS):
                rows.append(
                    dict(
                        seed=seed,
                        dose=d,
                        contrast=name,
                        metric=metric,
                        estimate=val[:, i].mean(),
                        low=lo[i],
                        high=hi[i],
                        cases=t.sum(),
                        series=len(val),
                        groups=len(group),
                        dates=len(np.unique(data["day"][t])),
                        positive_series=(val[:, i] > 0).sum(),
                        positive_groups=(groups[name][:, i] > 0).sum(),
                    )
                )
        for k, name in enumerate(ARMS):
            v = 100 * (1 - site[:, k, 1, 0].mean() / site[:, k, 0, 0].mean())
            lo, hi = np.percentile(100 * (1 - rep[:, k, 1, 0] / rep[:, k, 0, 0]), [2.5, 97.5])
            rows.append(
                dict(
                    seed=seed,
                    dose=d,
                    contrast=name,
                    metric="crps_revision_pct",
                    estimate=v,
                    low=lo,
                    high=hi,
                    cases=t.sum(),
                    series=len(site),
                    groups=len(group),
                    dates=len(np.unique(data["day"][t])),
                    positive_series=(site[:, k, 1, 0] < site[:, k, 0, 0]).sum(),
                    positive_groups=(group[:, k, 1, 0] < group[:, k, 0, 0]).sum(),
                )
            )
    return pd.DataFrame(rows)


def clean(data, which, scored, name):
    site, group, rep = inference(data, which, scored)
    rows = []
    for m, key in enumerate(METRICS):
        for label, idx in [("early", 0), ("late", 1), ("revision", None)]:

            def calculate(x, idx=idx, m=m):
                return x[:, 0, m] - x[:, 1, m] if idx is None else x[:, idx, m]

            a = calculate(site)
            lo, hi = np.percentile(calculate(rep), [2.5, 97.5])
            rows.append(
                dict(
                    sample=name,
                    origin=label,
                    metric=key,
                    estimate=a.mean(),
                    low=lo,
                    high=hi,
                    cases=int(which.sum()),
                    series=len(site),
                    groups=len(group),
                    dates=len(np.unique(data["day"][which])),
                    positive_series=(a > 0).sum(),
                    positive_groups=(calculate(group) > 0).sum(),
                )
            )
    return pd.DataFrame(rows)
