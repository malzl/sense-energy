"""PathFM-125M metrics and chronology checks against the public replication archive."""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

PUBLIC = (
    "proenfo_gfc12",
    "proenfo_gfc14",
    "proenfo_gfc17",
    "ercot_1H",
    "entsoe_1H",
    "neso",
    "europe",
)


def crps(x, y):
    # Equally weighted empirical law. Each last dimension is one ensemble.
    n = x.shape[-1]
    correction = np.sort(x, axis=-1) @ ((2 * np.arange(n) + 1 - n) / n**2)
    return 100 * (np.abs(x - y[..., None]).mean(-1) - correction)


def minimum(x):
    sx = np.sort(x, axis=-1)[..., ::-1]
    floors = (sx.cumsum(axis=-1) - 0.4) / np.arange(1, x.shape[-1] + 1)
    return np.maximum.reduce([floors.max(-1), sx[..., 0] - 0.2, np.zeros_like(sx[..., 0])])


def quant(x, p):
    return np.quantile(x, p, axis=-1, method="inverted_cdf")


def targets(x):
    return {
        "ramp": np.abs(np.diff(x, axis=-1)).max(-1),
        "peak": x.max(-1),
        "minimum": minimum(x),
        "total": x.mean(-1),
    }


def transfer(x, h):
    assert x.shape[1] % 28 == 0
    ranks = x.argsort(1, kind="stable").argsort(1)
    margins = np.sort(h, 1).repeat(x.shape[1] // 28, axis=1)
    z = np.take_along_axis(margins, ranks, axis=1)
    np.testing.assert_array_equal(np.sort(z, 1), margins)
    return z


def evaluate(paths, actual, block_reductions):
    x, obs = targets(paths), targets(actual)
    result = {"hourly": crps(paths.swapaxes(1, 2), actual).mean(1)}
    for k in x:
        z, y = x[k], obs[k]
        result[k] = crps(z, y)
        result["bias_" + k] = 100 * (z.mean(1) - y)
        if k == "total":
            continue
        for p in (50, 80, 90, 95):
            u = y - quant(z, p / 100)
            result[f"short_{p}_{k}"] = 100.0 * (u > 0)
            result[f"loss_{p}_{k}"] = np.maximum(p * u, (p - 100) * u)
    if block_reductions is None:
        return result
    reductions = block_reductions(paths)
    predicted = reductions.mean(1)
    actual_gain = block_reductions(actual)
    schedule = np.argmax(predicted >= predicted.max(1, keepdims=True) - 1.0e-12, axis=1)
    chosen = np.arange(len(schedule)), schedule
    result["realised_gain"] = 100 * actual_gain[chosen]
    result["oracle_gain"] = 100 * actual_gain.max(1)
    peak_residual = x["peak"][:, :, None] - reductions
    obs_residual = obs["peak"][:, None] - actual_gain
    result["mean_block_peak"] = crps(peak_residual.swapaxes(1, 2), obs_residual).mean(1)
    result["mean_block_gain"] = crps(reductions.swapaxes(1, 2), actual_gain).mean(1)
    return result


def inputs(args, task, label):
    from reproduce_gb.forecast import array_hash

    src = np.load(args.inputs / f"{task}_{label}_contexts.npz")
    if task.startswith("portugal_"):
        file = "original_fit.npz" if label == "train" else task.split("_")[1] + "_test.npz"
        with np.load(args.archives / file) as z:
            arr = dict(h=z["h"], y=z["y"], series=z["j"], block=z["b"], cluster=z["cluster"])
    elif task in {"ontario", "brazil", "sites"}:
        arr = dict(np.load(args.archives / f"chronos_{task}_{label}_x.npz"))
        meta = pd.read_csv(args.archives / f"chronos_{task}_{label}_meta.csv")
        arr.update(
            series=meta.j.to_numpy(), block=meta.b.to_numpy(), cluster=meta.cluster.to_numpy()
        )
    else:
        lookup = f"{label}.npz" if task == "neso" else f"{task}_{label}.npz"
        arr = dict(np.load(args.archives / lookup))
        if task == "neso":
            n = len(arr["y"])
            arr.update(
                series=np.zeros(n, dtype=int),
                block=(np.arange(n) - (n if label == "train" else 0)) // 2,
            )
        hashes = json.loads((args.replication / "reproduce_fev/manifest.json").read_text())
        for k, digest in hashes[task][label].items():
            assert array_hash(arr[k]) == digest, (task, label, k)
    for k in ("series", "block"):
        np.testing.assert_array_equal(src[k], arr[k])
    return src, arr


def make_interval(data):
    # Same paired Bayesian bootstrap as reproduce_fev, but weights for sites in
    # a common trust are shared, matching the original clinical analyses.
    _, j = np.unique(data["series"], return_inverse=True)
    _, b = np.unique(data["block"], return_inverse=True)
    frame = pd.DataFrame(dict(s=j, c=data.get("cluster", j))).groupby("s").c
    assert (frame.first() == frame.min()).all() and (frame.first() == frame.max()).all()
    cluster = pd.factorize(frame.first())[0]
    s = j.max() + 1

    def counts(v):
        return np.bincount(b * s + j, weights=v, minlength=(b.max() + 1) * s).reshape(-1, s)

    n = counts(None)
    t = np.random.default_rng(413).exponential(size=(3999, len(n)))
    w = np.random.default_rng(1324).exponential(size=(len(t), cluster.max() + 1))[:, cluster]
    weights = (w / w.sum(axis=1, keepdims=True)) / (t @ n)

    def interval(delta):
        return np.quantile(((t @ counts(delta)) * weights).sum(1), [0.025, 0.975])

    return interval


def calculate(args, task):
    from reproduce_fev.score import mass
    from reproduce_gb.protected import block_reductions

    src, arr = inputs(args, task, "test")
    y, h = arr["y"], arr["h"]
    f = args.paths / f"{task}_test_pathfm.npy"
    path = np.load(f, mmap_mode="r")
    assert path.shape == (len(y), 112, 168)
    norm = src["context"].mean(1)
    records = []
    if args.core:
        block_reductions = None
    for lo in range(0, len(path), 36):
        sl = slice(lo, lo + 36)
        z = path[sl].astype(float) / norm[sl, None, None]
        variants = {
            "history": h[sl],
            "pathfm": np.maximum(z, 0.0),
            "pathfm28": np.maximum(z[:, :28], 0.0),
        }
        if not args.core:
            variants.update(transfer=transfer(z, h[sl]), transfer28=transfer(z[:, :28], h[sl]))
        data = {name: evaluate(v, y[sl], block_reductions) for name, v in variants.items()}
        for name in ("transfer", "transfer28") if not args.core else ():
            np.testing.assert_allclose(
                data[name]["hourly"], data["history"]["hourly"], atol=1.0e-10, rtol=0.0
            )
        records.append(data)
    scores = {
        name: {k: np.concatenate([z[name][k] for z in records]) for k in metrics}
        for name, metrics in records[0].items()
    }
    assert all(np.isfinite(v).all() for d in scores.values() for v in d.values())
    if args.per_case:
        np.savez(
            args.per_case / f"{task}_path_scores.npz",
            **{f"{n}_{k}": v for n, d in scores.items() for k, v in d.items()},
        )
    m = mass(arr)
    if task in PUBLIC and not args.core:
        b = pd.read_csv(args.replication / "results/public/budget.csv").set_index("task")
        np.testing.assert_allclose(
            m @ scores["history"]["ramp"], b.loc[task, "history"], atol=1.0e-9, rtol=0.0
        )
        g = pd.read_csv(args.replication / "results/public/blocks.csv").set_index("task")
        np.testing.assert_allclose(
            m @ scores["history"]["realised_gain"], g.loc[task, "realised"], atol=1.0e-9, rtol=0.0
        )
    rows = []
    interval = make_interval(arr)
    for name, d in scores.items():
        for k, v in d.items():
            ref = scores["history"][k]
            delta = v - ref
            lo, hi = interval(delta)
            diffs = pd.Series(delta).groupby(arr["series"]).mean().to_numpy()
            rows.append(
                dict(
                    task=task,
                    method=name,
                    metric=k,
                    mean=m @ v,
                    reference=m @ ref,
                    diff=m @ delta,
                    low=lo,
                    high=hi,
                    lower=(diffs < -1.0e-10).sum(),
                    higher=(diffs > 1.0e-10).sum(),
                    n=len(y),
                    series=len(diffs),
                    blocks=len(np.unique(arr["block"])),
                )
            )
    result = pd.DataFrame(rows)
    print(task, flush=True)
    print(
        result.query("metric in ('ramp','peak','minimum','hourly','realised_gain','short_90_ramp')")
        .pivot(index="method", columns="metric", values="mean")
        .round(4)
        .to_string(),
        flush=True,
    )
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ["replication", "inputs", "archives", "paths", "out"]:
        p.add_argument(key, type=Path)
    p.add_argument(
        "--tasks",
        nargs="+",
        default=PUBLIC,
        choices=(*PUBLIC, "ontario", "brazil", "sites", "portugal_original", "portugal_additional"),
    )
    p.add_argument("--core", action="store_true", help="Exclude block scenarios and rank transfer")
    p.add_argument("--per-case", type=Path)
    args = p.parse_args()
    sys.path.insert(0, str(args.replication.resolve()))
    summaries = [calculate(args, t) for t in args.tasks]
    pd.concat(summaries, ignore_index=True).to_csv(args.out, index=False)
