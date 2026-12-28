"""Estimate the effect of replacing one random training crop by count reweighting.

Only the random-origin training datasets are used. Target observations never
enter the sampling probabilities except via the common data completeness mask.
"""

import argparse
import time

import numpy as np
import pandas as pd
from sampling import DOSES, GAP, OUT, SEEDS, SIZES, SOURCES, C, H, blocks, read

LABELS = ["any_label", "complete_label", "exact", "partial_label", "context_only", "neither"]


def partition(day):
    t = day * 48
    # Training labels are [origin, origin+H) and context is [origin-C, origin).
    return [
        (t - H + 1, t + 48),
        (t + 48 - H, t + 1),
        (t - GAP, t - GAP + 1),
        (t - H + 1, t + 48),
        (t + 48, t + 48 + C),
    ]


def counts(d, period, seed):
    """Actual and expected crop counts per case. Valid starts include exactly H labels."""
    days, sites = d["day"], d["j"]
    bounds = partition(days)
    result = {k: np.zeros((2, len(LABELS), len(days))) for k in DOSES}
    for fold in (0, 1):
        ids = np.flatnonzero(d["fold"] == fold)
        site = sites[:, None] == ids[None, :]
        candidates = site.any(1)
        end = d["ends"][period]
        from sampling import WINDOW

        begin = end - WINDOW
        draws = list(blocks(d, fold, period, seed))
        for j in ids:
            pos = np.flatnonzero(sites == j)
            eligible = np.flatnonzero(d["good"][j, begin : end - H + 1]) + begin

            def values(a, pos=pos):
                c = np.stack(
                    [np.searchsorted(a, b[pos]) - np.searchsorted(a, v[pos]) for v, b in bounds]
                )
                c[3] -= c[1]
                rest = len(a) - c[0] - c[4]
                return np.vstack([c, rest])

            pop = values(eligible) / len(eligible) / len(ids)
            for dose in DOSES:
                n = sum(len(a) for a, b in draws[:dose])
                realised = np.sort(np.concatenate([b[a == j] for a, b in draws[:dose]]))
                obs = values(realised)
                ix = result[dose]
                ix[0][:, pos] = obs
                ix[1][:, pos] = n * pop
                assert (obs[2] <= obs[1]).all() and (obs[1] + obs[3] == obs[0]).all()
                assert np.all(obs >= 0) and np.all(obs[0] + obs[4] + obs[-1] == len(realised))
        assert np.all([np.min(a[1, -1, candidates]) > 0 for a in result.values()])
    return result


def weight(x, j, keep):
    z = keep / np.maximum(np.bincount(j, weights=keep)[j], 1)
    return np.sum(x * z, axis=-1) / z.sum()


def estimator(loss, actual, expected, k, ref=-1):
    """Cross-seed centring removes each case's level from the unbiased replacement estimator."""
    ok = (expected[k] > 0) & (expected[ref] > 0)
    ratio = np.zeros_like(loss)
    ratio[:, ok] = actual[:, k, ok] / expected[k, ok] - actual[:, ref, ok] / expected[ref, ok]
    centered = (loss - loss.mean(0)) * len(loss) / (len(loss) - 1)
    return ratio * centered, ok


def analyse(source):
    d = read(source)
    draws = [counts(d, 1, seed) for seed in SEEDS]
    output = []
    j = d["j"]
    for ix, dose in enumerate(DOSES):
        actual = np.stack([u[dose][0] for u in draws])
        expected = draws[0][dose][1]
        assert all(np.array_equal(u[dose][1], expected) for u in draws)
        for size in SIZES:

            def losses(condition, ix=ix, size=size):
                arr = []
                for seed in SEEDS:
                    items = [
                        read(f"{source}_{size}_{seed}_{fold}_{condition}")["score"][ix]
                        for fold in (0, 1)
                    ]
                    arr.append(np.where(d["fold"][j] == 0, items[0], items[1]).astype(float))
                return np.stack(arr)

            full = losses(1)
            for k, name in enumerate(LABELS[:-1]):
                est, ok = estimator(full, actual, expected, k)
                assert ok.any()
                detrend = weight(est, j, ok)
                total = weight(full, j, ok)
                sub = []
                for a in range(len(SEEDS)):
                    select = np.arange(len(SEEDS)) != a
                    z, _ = estimator(full[select], actual[select], expected, k)
                    sub.append(weight(z, j, ok).mean())
                output.append(
                    dict(
                        source=source,
                        model=size,
                        dose=dose,
                        condition=name,
                        individuals=len(np.unique(j[ok])),
                        cases=ok.sum(),
                        observed_frequency=weight((actual[:, k] > 0), j, ok).mean(),
                        expected=weight(expected[k], j, ok),
                        mean_count=weight(actual[:, k], j, ok).mean(),
                        mean_score=total.mean(),
                        score_change=detrend.mean(),
                        min_two_seed=min(sub),
                        max_two_seed=max(sub),
                    )
                )
    return output


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--wait", type=int, default=0)
    args = p.parse_args()
    t = time.monotonic()
    for source in SOURCES:
        need = [
            OUT / f"{source}_{m}_{seed}_{f}_1.npz" for m in SIZES for seed in SEEDS for f in (0, 1)
        ]
        while not all(k.exists() for k in need):
            if time.monotonic() - t > args.wait:
                raise TimeoutError([k.name for k in need if not k.exists()])
            time.sleep(8)
        out = pd.DataFrame(analyse(source))
        out.to_csv(OUT / f"replacement_{source}.csv", index=False)
        print(out.round(4).to_string(index=False), flush=True)
