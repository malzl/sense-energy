"""Separate exposure from the choice of a disjoint example on development data."""

import argparse
import multiprocessing as mp
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd
import torch
from experiments import OUT, boot, panel
from exposure import SHIFTS, samples
from sparse import SEEDS, fit

PLANS = dict(zip(SEEDS, (1289, 1871, 1459), strict=True))
PAIRS = [
    ("off", "exact_off"),
    ("off", "placebo"),
    ("placebo", "exact_off"),
    ("aligned", "exact_aligned"),
]


def prepare(source):
    with patch("exposure.panel", lambda s: panel(s, final=False, raw=True)):
        day, j, group, x, scale = samples(source, {**SHIFTS, "matched": -672})
    assert np.diff(np.unique(day)).min() * 48 > 672 + 399
    a = x[:, list(SHIFTS).index("exact")].contiguous().numpy()
    p = x[:, list(SHIFTS).index("prior")].contiguous().numpy()
    m = x[:, -1].contiguous().numpy()
    for block in (a, p, m):
        assert np.isfinite(block[:, 336:]).all()
    return (day, j, group), (a, p, m, scale)


def allocate(j, seed):
    rng = np.random.default_rng(PLANS[seed])
    mask = np.zeros(len(j), bool)
    for k in np.unique(j):
        mask[rng.choice(np.flatnonzero(j == k))] = True
    return mask


def work(job):
    source, seed, policy, mask, data = job
    x, p, m, scale = data
    replace = mask if policy in ("exact_off", "exact_aligned", "placebo") else np.zeros_like(mask)
    choices = {policy: np.tile(replace, (16, 1))}
    raw = m if policy == "placebo" else x
    earlier = m if policy in ("aligned", "exact_aligned") else p
    return fit((source, seed, "contiguous", policy, (raw, earlier, scale, choices)))


def report(meta, results):
    day, j, g = meta
    rows = []
    # Average within each series before combining plans. Each plan selects a different day.
    values = []
    for seed in SEEDS:
        focal = allocate(j, seed)
        for group, take in [
            ("selected", focal),
            ("remaining", ~focal),
            ("all", np.ones_like(focal)),
        ]:
            assert np.array_equal(np.unique(j), np.unique(j[take]))
            y = np.stack(
                [results[seed, pr][take] - results[seed, alt][take] for pr, alt in PAIRS], axis=1
            )
            values.append((seed, group, take, y[:, :, 0] - y[:, :, 1]))
    for group in ("selected", "remaining", "all"):
        blocks = [(s, take, y) for s, a, take, y in values if a == group]
        # The same bootstrap weights must apply to the different draws of focal days.
        # Store case rows across the three schedules, with zeros for days not chosen
        # and a within-series factor so the day average is the chosen subset mean.
        matrix = []
        for _seed, take, v in blocks:
            b = np.zeros((len(day), len(PAIRS)))
            b[take] = v * (np.bincount(j)[j[take]] / np.bincount(j[take])[j[take]])[:, None]
            matrix.append(b)
        arr = np.stack(matrix, axis=1)
        # Recompute the weights of each distinct selected sample in a paired resample.
        # Day-reweighting zeros would distort the bootstrap for selected cases,
        # so use the stacked plan records, keeping the date and group together.
        take = np.concatenate([np.flatnonzero(t) for _, t, v in blocks])
        v = np.concatenate([v for _, t, v in blocks])
        site, draws = boot(v, day[take], j[take], g[take], draws=2000, block=28)
        byseed = np.stack([arr[j == a].mean(0) for a in np.unique(j)]).mean(0)
        np.testing.assert_allclose(byseed.mean(0), site.mean(0), atol=1e-8)
        for k, (pr, alt) in enumerate(PAIRS):
            lo, hi = np.percentile(draws[:, k], [2.5, 97.5])
            rows.append(
                dict(
                    group=group,
                    base=pr,
                    variant=alt,
                    n=len(take) // len(SEEDS),
                    sites=len(site),
                    estimate=site[:, k].mean(),
                    low=lo,
                    high=hi,
                    **{f"s{s}": byseed[m, k] for m, s in enumerate(SEEDS)},
                )
            )
    return pd.DataFrame(rows)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--sources", nargs="+", default=["sense", "uci"])
    parser.add_argument("--jobs", type=int, default=3)
    parser.add_argument("--out", type=Path, default=OUT)
    args = parser.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    torch.set_num_threads(1)
    data = {s: prepare(s) for s in args.sources}
    res = {s: {} for s in data}
    jobs = [
        (s, seed, policy, allocate(meta[1], seed), d)
        for seed in SEEDS
        for policy in ("off", "aligned", "placebo", "exact_off", "exact_aligned")
        for s, (meta, d) in data.items()
    ]
    with ProcessPoolExecutor(max_workers=args.jobs, mp_context=mp.get_context("spawn")) as workers:
        for s, seed, _h, policy, val in workers.map(work, jobs):
            res[s][seed, policy] = val
            if len(res[s]) == len(SEEDS) * 5:
                out = report(data[s][0], res[s])
                out.to_csv(args.out / f"aligned_{s}.csv", index=False, float_format="%.12g")
                print(out.round(5).to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
