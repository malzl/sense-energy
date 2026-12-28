"""Use the PathFM empirical scoring code on matched, unmodified public samples."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path

import numpy as np
import pandas as pd
from panel import RESULT, inputs, sources
from pathfm_check import official
from pathfm_matched import OUTPUT, N


def forecasts(group, models, source):
    root = RESULT / group
    if group == "projection":
        for suffix in ("", "_increment"):
            yield "base", "projected_chain" + suffix, np.load(root / (source + suffix + ".npy"))
        return
    for model in models:
        with np.load(root / model / (source + ".npz")) as f:
            for key in sorted(f.files):
                yield model, key, f[key]


def score(source, *, repo, group, models):
    data = inputs(source)
    rows = []
    for model, method, x in forecasts(group, models, source):
        if x.shape != (len(data["y"]), N, data["y"].shape[1]) or not np.isfinite(x).all():
            raise ValueError(f"{model} {method} {source}: invalid samples {x.shape}")
        metrics = official(repo, source, x.astype(np.float32, copy=False), data)
        values = np.asarray(list(metrics.values()))
        assert (values >= 0).all()
        gm = 0.0 if (values == 0).any() else np.exp(np.mean(np.log(values)))
        rows.append(
            dict(
                model=model,
                method=method,
                source=source,
                items=len(x),
                windows=len(np.unique(data["window"])),
                **metrics,
                fps6=gm,
            )
        )
    return rows


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--repo", type=Path, required=True)
    p.add_argument("--group", required=True, choices=["controls", "projection", "alternatives"])
    p.add_argument("--models", nargs="+")
    p.add_argument("--csv", type=Path)
    p.add_argument("--workers", type=int, default=2)
    args = p.parse_args()
    root = RESULT / args.group
    if args.group == "projection":
        models = ["base"]
    else:
        models = args.models or sorted(d.name for d in root.iterdir() if d.is_dir())
    public = [s for s in sources() if s != "sense"]
    evaluate = partial(score, repo=args.repo.resolve(), group=args.group, models=models)
    with ProcessPoolExecutor(max_workers=args.workers) as executor:
        df = pd.DataFrame([row for rows in executor.map(evaluate, public) for row in rows])
    assert set(df.model) == set(models)
    checks = df.groupby(["model", "method"]).agg(
        tasks=("source", "nunique"), items=("items", "sum")
    )
    assert (checks.tasks == 31).all() and (checks["items"] == 7075).all()
    out = args.csv or OUTPUT / f"public_{args.group}.csv"
    df.sort_values(["model", "method", "source"]).to_csv(out, index=False)
    print(checks, "\n", out)


if __name__ == "__main__":
    main()
