"""Reassign crop origins in the full arm under the sharp null of date invariance.

Condition on the sequence of sites, observed training masks and all other
training randomness. No refits are needed under this null. A null reference
range is not an interval estimate of a treatment effect.
"""

import argparse
import time

import numpy as np
import pandas as pd
from local_effect import LABELS, counts, partition
from sampling import DOSES, OUT, SEEDS, SIZES, SOURCES, WINDOW, H, blocks, read


def lookup(at, day, w, mu):
    """Weight for each possible training origin. Each case contributes on at most five ranges."""
    ranges = partition(day)

    def table(bounds, coeff):
        left, right = [np.searchsorted(at, a) for a in bounds]
        t = np.bincount(left, weights=coeff, minlength=len(at) + 1)
        t -= np.bincount(right, weights=coeff, minlength=len(at) + 1)
        return t[:-1].cumsum()

    res = []
    for k in range(len(ranges)):
        good = mu[k] > 0
        z = w * good / (max(good.sum(), 1))
        ref = z / mu[-1]
        term = z / np.where(good, mu[k], 1)
        v = table(ranges[k], term)
        if k == 3:
            v -= table(ranges[1], term)
        v += table(ranges[0], ref) + table(ranges[4], ref) - ref.sum()
        res.append(v)
    return np.stack(res)


def check(source, replicates):
    d = read(source)
    expected = counts(d, 1, SEEDS[0])[4][1]
    obs = pd.read_csv(OUT / f"replacement_{source}.csv")
    obs = obs[obs.dose == 4].copy()
    assert obs.model.to_list() == [s for s in SIZES for k in LABELS[:-1]]
    assert obs.condition.to_list() == LABELS[:-1] * len(SIZES)
    rng = np.random.default_rng(1161202)
    losses = []
    for size in SIZES:
        rows = []
        for seed in SEEDS:
            series = [read(f"{source}_{size}_{seed}_{fold}_1")["score"][-1] for fold in (0, 1)]
            rows.append(np.where(d["fold"][d["j"]] == 0, *series))
        losses.append(np.array(rows, dtype=float))
    losses = np.stack(losses)
    assert DOSES[-1] == 4
    centered = (losses - losses.mean(1, keepdims=True)) / (len(SEEDS) - 1)
    groups = np.array([(np.bincount(d["j"], weights=z > 0) > 0).sum() for z in expected[:-1]])
    divisor = np.tile(groups, len(SIZES))
    sims = np.zeros((len(obs), replicates + 1))
    mean = np.zeros(len(obs))
    end = d["ends"][1]
    begin = end - WINDOW
    for fold in (0, 1):
        for h, seed in enumerate(SEEDS):
            ids, at = map(np.concatenate, zip(*blocks(d, fold, 1, seed), strict=True))
            for j in np.flatnonzero(d["fold"] == fold):
                possible = np.flatnonzero(d["good"][j, begin : end - H + 1]) + begin
                values = at[ids == j]
                ix = np.searchsorted(possible, values)
                assert np.array_equal(possible[ix], values)
                cases = np.flatnonzero(d["j"] == j)
                a = np.concatenate(
                    [
                        lookup(possible, d["day"][cases], v[h, cases], expected[:, cases])
                        for v in centered
                    ]
                )
                a /= divisor[:, None]
                # All eligible dates are equally likely given this site.
                mean += a.mean(axis=1) * len(ix)
                sims[:, 0] += a[:, ix].sum(axis=1)
                for start in range(1, replicates + 1, 200):
                    n = min(200, replicates + 1 - start)
                    shifted = rng.integers(len(possible), size=(n, len(ix)), dtype=np.int32)
                    for k, row in enumerate(a):
                        sims[k, start : start + n] += row[shifted].sum(axis=1)
    np.testing.assert_allclose(sims[:, 0], obs.score_change, atol=2e-8, rtol=1e-5)
    np.testing.assert_allclose(mean, 0, atol=1.0e-9)
    obs["draws"] = replicates
    obs["null025"], obs["null975"] = np.quantile(sims[:, 1:], [0.025, 0.975], axis=1)
    obs["p_mc"] = (np.abs(sims) >= np.abs(sims[:, 0, None])).mean(axis=1)
    obs["p_bonferroni"] = (obs.p_mc * len(SOURCES) * len(obs)).clip(upper=1)
    return obs


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--wait", type=int, default=10)
    p.add_argument("--replicates", type=int, default=999)
    args = p.parse_args()
    t = time.monotonic()
    for source in SOURCES:
        while not (OUT / f"replacement_{source}.csv").exists():
            if time.monotonic() - t > args.wait:
                raise TimeoutError(source)
            time.sleep(3)
        out = check(source, args.replicates)
        out.to_csv(OUT / f"randomisation_{source}.csv", index=False)
        print(out.round(5).to_string(index=False), flush=True)
