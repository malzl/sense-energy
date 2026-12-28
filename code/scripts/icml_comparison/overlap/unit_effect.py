"""Access to evaluation labels and sensitivity to the encoding of identical data."""

import argparse
import time

import numpy as np
import pandas as pd
from sampling import OUT, SEEDS, SOURCES, read


def combine(source, seeds=SEEDS):
    from experiments import boot

    d = read(source)
    raw = read(f"units_{source}_frozen")
    ids = raw["ids"]
    site = d["j"][ids]
    fold = d["fold"][site]
    j = np.unique(site, return_inverse=True)[1]
    result = {"frozen": np.broadcast_to(raw["values"], (len(seeds), *raw["values"].shape))}
    for k, names in enumerate([("prefix", "disjoint"), ("full", "contemporary")]):
        scores = []
        for seed in seeds:
            u = [read(f"units_{source}_tiny_{seed}_{z}_{k}") for z in range(2)]
            for a in u:
                np.testing.assert_array_equal(a["ids"], ids)
            scores.append(np.stack([v["values"] for v in u]))
        a = np.stack(scores)
        for i, name in enumerate(names):
            result[name] = np.where(fold == i, a[:, 0], a[:, 1])
    v = np.stack(list(result.values()), axis=1).transpose(4, 0, 1, 2, 3).astype(float)
    assert v.shape == (len(ids), len(seeds), 5, 3, 2) and np.isfinite(v).all()
    point, draws = boot(
        v.mean(1).reshape(len(ids), -1), d["day"][ids], j, d["g"][site], draws=3999, seed=7891
    )
    per_seed = np.stack([v[j == k].mean(0) for k in range(j.max() + 1)]).mean(0)
    all_scores = np.concatenate(
        [point.mean(axis=0, keepdims=True), draws, per_seed.reshape(len(seeds), -1)]
    ).reshape(-1, 5, 3, 2)
    np.testing.assert_allclose(per_seed.mean(0), all_scores[0])
    rows = []
    for i, metric in enumerate(["crps", "mae"]):
        scores = {name: all_scores[:, k, :, i] for k, name in enumerate(result)}

        def add(kind, arm, x, metric=metric):
            low, high = np.percentile(x[1:4000], [2.5, 97.5])
            rows.append(
                dict(
                    source=source,
                    metric=metric,
                    kind=kind,
                    arm=arm,
                    n=len(ids),
                    series=len(point),
                    n_seeds=len(seeds),
                    estimate=x[0],
                    low=low,
                    high=high,
                    seed_min=x[4000:].min(),
                    seed_max=x[4000:].max(),
                )
            )

        for name, x in scores.items():
            for ix, label in enumerate(["coarse", "repeated", "original"]):
                add("score_" + label, name, x[:, ix])
        for ix, tag in [(1, "repeated"), (2, "original")]:
            gains = {name: 100 * (1 - x[:, ix] / x[:, 0]) for name, x in scores.items()}
            for name, g in gains.items():
                add("gain_" + tag, name, g)
            delta = gains["full"] - gains["prefix"]
            calendar = gains["contemporary"] - gains["disjoint"]
            for name, z in zip(
                ["full_vs_prefix", "contemporary_vs_disjoint", "interaction"],
                [delta, calendar, delta - calendar],
                strict=True,
            ):
                add("shift_" + tag, name, z)

        for name, x in scores.items():
            add("information", name, 100 * (x[:, 1] - x[:, 2]) / x[:, 0])
            add("original_vs_repeat", name, 100 * (1 - x[:, 2] / x[:, 1]))
        for ix, tag in [(1, "repeated"), (2, "original")]:
            gains = {name: x[:, 0] - x[:, ix] for name, x in scores.items()}
            for name, g in gains.items():
                add("points_" + tag, name, g)
            delta = gains["full"] - gains["prefix"]
            calendar = gains["contemporary"] - gains["disjoint"]
            add("interaction_points_" + tag, "interaction", delta - calendar)
            add(
                "access_" + tag,
                "full_vs_disjoint",
                100 * (scores["full"][:, 0] - scores["full"][:, ix]) / scores["full"][:, 0]
                - 100
                * (scores["disjoint"][:, 0] - scores["disjoint"][:, ix])
                / scores["disjoint"][:, 0],
            )
        for ix, label in enumerate(["coarse", "repeated", "original"]):
            s = {
                name: 100 * (1 - scores[a][:, ix] / scores[b][:, ix])
                for name, a, b in [
                    ("full_vs_prefix", "full", "prefix"),
                    ("contemporary_vs_disjoint", "contemporary", "disjoint"),
                ]
            }
            for name, z in s.items():
                add("period_" + label, name, z)
    return pd.DataFrame(rows)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--wait", type=int, default=5)
    limit = time.monotonic() + p.parse_args().wait
    for source in SOURCES:
        need = [
            OUT / f"units_{source}_tiny_{s}_{f}_{k}.npz"
            for s in SEEDS
            for f in [0, 1]
            for k in [0, 1]
        ]
        while not all(k.exists() for k in need):
            if time.monotonic() > limit:
                raise TimeoutError(source)
            time.sleep(3)
        out = combine(source)
        out.to_csv(OUT / f"units_{source}.csv", index=False)
        print(
            out[(out.metric == "crps") & (~out.kind.str.startswith("score"))]
            .round(3)
            .to_string(index=False),
            flush=True,
        )
