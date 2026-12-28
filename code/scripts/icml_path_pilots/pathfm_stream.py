"""Stream official fev windows, retaining native inputs and per-dimension thresholds.

Only the local parquet reader is different from the benchmark. In-memory Arrow
tables avoid a second on-disk copy in the Datasets cache. No model is run here.
"""

import argparse
import gc
import json
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import datasets
import fev
import numpy as np
import pandas as pd
import pyarrow.compute as pc
import pyarrow.parquet as pq
import yaml
from panel import HUB, PUBLIC
from pathfm_matched import OUTPUT, digest

CACHE = HUB / "datasets--autogluon--fev_datasets/snapshots/d3e7e720f4158eab03ebcb021f1cce779cd92acc"


def tasks(repo, *, all_tasks=False):
    """Map original task names to protocol settings and global random stream index."""
    protocol = Path(repo) / "src/pathfm/benchmarks/protocols"
    configs = yaml.safe_load((protocol / "fev-tasks.yaml").read_text())["tasks"]
    fps = pd.read_csv(protocol / "fps-seasonal-naive.csv").dropna().task_name
    kept = set(fps)
    assert len(kept) == 94 and len(configs) == 100
    result = {}
    for index, cfg in enumerate(configs):
        name = cfg.get("task_name", cfg["dataset_config"])
        if all_tasks or name in kept:
            result[name] = (index, cfg)
    assert len(result) == (100 if all_tasks else 94)
    return result


def local_paths(root=CACHE):
    paths = {}
    for path in root.rglob("*.parquet"):
        key = "_".join(path.parent.relative_to(root).parts)
        if key in paths:
            raise ValueError(f"Ambiguous input for {key}")
        paths[key] = path
    return paths


def open_task(cfg, path):
    """Reproduce fev.Task._load_dataset ordering on the pinned wide tables only."""
    task = fev.Task(**cfg)
    if task.generate_univariate_targets_from is not None:
        raise ValueError("This reader expects wide fev-bench tables.")
    table = pq.read_table(path, use_threads=False)
    data = datasets.Dataset(table)
    assert data.features[task.id_column].dtype == "string"
    assert len(pc.unique(table[task.id_column])) == len(data)
    sorted_table = table.sort_by([(task.id_column, "ascending")])
    task._full_dataset = datasets.Dataset(sorted_table).with_format("numpy")
    task._freq = pd.infer_freq(task._full_dataset[0][task.timestamp_column])
    assert task._freq
    return task


def columns_as_flat(table, columns):
    return np.stack(
        [pc.list_flatten(table[c]).to_numpy(zero_copy_only=False) for c in columns],
        axis=1,
        dtype=np.float64,
    )


def windows(repo, cfg, *, root=CACHE, batch_size=64, history=8192):
    """Yield per-item batches without dropping missing targets or resampling series.

    ctx is [batch, dim, time]. Left padding is NaN. y is [batch, horizon, dim].
    se, tau, n_context and last are [batch, dim]. past, future are native fev
    input datasets. Yielded batches never cross the boundary of a forecast window.
    """
    src = str(Path(repo).resolve() / "src/pathfm")
    if src not in sys.path:
        sys.path.insert(0, src)
    from benchmarks.fev_data import context_stats_from_flat, seasonal_error_per_item

    assert batch_size >= 1 and history >= 1
    task = open_task(cfg, local_paths(root)[cfg["dataset_config"]])
    columns = task.target_columns
    for wi, window in enumerate(task.iter_windows(num_proc=1)):
        past, future, truth = window._get_past_future_test_data()
        assert not set(columns).intersection(future.column_names)
        assert not set(task.past_dynamic_columns).intersection(future.column_names)
        n = len(past)
        for i in range(0, n, batch_size):
            rows = range(i, min(i + batch_size, n))
            tx = past.select(rows)
            fx = future.select(rows)
            truth_table = truth.data.table.slice(i, len(rows))
            table = past.data.table.slice(i, len(rows))
            ids = np.asarray(table[task.id_column].to_pylist(), dtype=str)
            np.testing.assert_array_equal(ids, truth_table[task.id_column].to_pylist())
            lengths = pc.list_value_length(table[columns[0]]).to_numpy()
            x = columns_as_flat(table, columns)
            y = columns_as_flat(truth_table, columns).reshape(len(rows), task.horizon, -1)
            scale = seasonal_error_per_item(fev, x, lengths, task.seasonality)
            tau, last, nc = context_stats_from_flat(x, lengths, task.horizon)
            length = min(history, int(lengths.max()))
            ctx = np.full((len(ids), len(columns), length), np.nan, np.float32)
            for j, (end, size) in enumerate(zip(lengths.cumsum(), lengths, strict=True)):
                ctx[j, :, -size:] = x[end - min(size, history) : end].T
            yield dict(
                window=wi,
                cutoff=window.cutoff,
                offset=i,
                items=n,
                ids=ids,
                targets=columns,
                y=y,
                se=scale,
                tau=tau,
                last=last,
                n_context=nc,
                lengths=lengths,
                ctx=ctx,
                past=tx,
                future=fx,
            )


def score_stream(repo, cfg, forecast, *, root=CACHE, batch_size=64, history=8192):
    """Score one full public task with the released dump and scorer.

    The callback receives inputs only. Return [batch,32,horizon,target] draws.
    No data are carried over from a completed task. Set the model stream before
    each task and use a separate model state or seed for independent runs.
    """
    src = str(Path(repo).resolve() / "src/pathfm")
    if src not in sys.path:
        sys.path.insert(0, src)
    from benchmarks.fev_data import validate_samples, write_dump
    from benchmarks.path_scores import score_task

    payloads = []
    stats = {"num_windows": np.asarray(cfg["num_windows"])}
    for batch in windows(repo, cfg, root=root, batch_size=batch_size, history=history):
        y = batch.pop("y")
        n, h, dims = y.shape
        w = batch["window"]
        z = np.asarray(forecast(batch), dtype=np.float32)
        if z.shape != (n, 32, h, dims):
            raise ValueError(f"{cfg['dataset_config']}, window {w}: received {z.shape}")
        validate_samples(z, y, w)
        if batch["offset"] == 0:
            assert w == len(payloads)
            payloads.append({"cutoff": str(batch["cutoff"])})
            stats[f"w{w}_tau"] = np.empty((batch["items"], dims), np.float32)
        rows = slice(batch["offset"], batch["offset"] + n)
        stats[f"w{w}_tau"][rows] = batch["tau"]
        data = payloads[w]
        for key, values in [
            ("samples", z),
            ("y_true", y),
            ("seasonal_error", batch["se"]),
        ]:
            if key not in data:
                data[key] = np.empty((batch["items"], *values.shape[1:]), dtype=values.dtype)
            data[key][rows] = values
        data.setdefault("item_ids", []).extend(batch["ids"])
    assert len(payloads) == cfg["num_windows"]
    for w, data in enumerate(payloads):
        data["item_ids"] = np.asarray(data["item_ids"], dtype=str)
        assert len(data["item_ids"]) == len(data["y_true"])
        stats[f"w{w}_item_ids"] = data["item_ids"]
    meta = dict(
        task_name=cfg.get("task_name", cfg["dataset_config"]),
        horizon=cfg["horizon"],
        seasonality=cfg["seasonality"],
    )
    with TemporaryDirectory() as temp:
        fp = Path(temp) / "samples.npz"
        fs = Path(temp) / "context.npz"
        write_dump(fp, quantile_levels=cfg["quantile_levels"], windows=payloads, meta=meta)
        np.savez(fs, **stats)
        result = score_task(fp, copula="native", num_paths=32, seed=42, context_stats_path=fs)
    if any(row.get("excluded_nonfinite_forecast", 0) for row in result["exclusions"].values()):
        raise FloatingPointError("Nonfinite forecast during benchmark scoring.")
    return result


def audit(repo, cfg, root, batch_size):
    name = cfg.get("task_name", cfg["dataset_config"])
    src = name.replace("/", "__")
    pilot = PUBLIC / "data" / (src + ".npz")
    ref = {}
    if pilot.exists():
        with np.load(pilot) as z:
            ref = {k: z[k] for k in ("y", "se", "tau", "window")}
    count = n_bad_y = n_bad_tau = n_empty = n_bad_scale = n_missing = 0
    for b in windows(repo, cfg, root=root, batch_size=batch_size):
        y = b["y"]
        rows, h, dims = y.shape
        n_bad_y += int((~np.isfinite(y).all(axis=1)).sum())
        n_empty += int((b["n_context"] == 0).sum())
        n_bad_tau += int((~np.isfinite(b["tau"])).sum())
        n_bad_scale += int((~np.isfinite(b["se"]) | (b["se"] <= 0)).sum())
        n_missing += int((b["n_context"] < b["lengths"][:, None]).sum())
        if ref:
            sl = slice(count, count + rows)
            np.testing.assert_array_equal(ref["window"][sl], b["window"])
            np.testing.assert_allclose(ref["y"][sl], y[:, :, 0], equal_nan=True)
            np.testing.assert_allclose(ref["se"][sl], b["se"][:, 0], equal_nan=True)
            np.testing.assert_allclose(ref["tau"][sl], b["tau"][:, 0], equal_nan=True)
        count += rows
    if ref:
        assert count == len(ref["window"])
    return dict(
        source=src,
        config=cfg["dataset_config"],
        pilot=bool(ref),
        items=count,
        dims=dims,
        windows=cfg["num_windows"],
        horizon=h,
        known=len(cfg.get("known_dynamic_columns", [])),
        past=len(cfg.get("past_dynamic_columns", [])),
        static=len(cfg.get("static_columns", [])),
        channels=count * dims,
        samples_bytes=count * dims * h * 32 * 4,
        partial_history=n_missing,
        empty_history=n_empty,
        bad_y=n_bad_y,
        bad_tau=n_bad_tau,
        bad_scale=n_bad_scale,
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--repo", type=Path, required=True)
    parser.add_argument("--root", type=Path, default=CACHE)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--metadata", type=Path)
    parser.add_argument("--csv", type=Path, default=OUTPUT / "public_inventory.csv")
    parser.add_argument("--tasks", nargs="+")
    parser.add_argument("--all-tasks", action="store_true")
    args = parser.parse_args()
    configs = tasks(args.repo, all_tasks=args.all_tasks)
    paths = local_paths(args.root)
    if args.metadata:
        meta = json.loads(args.metadata.read_text())
        protocols = args.repo / "src/pathfm/benchmarks/protocols"
        assert (
            meta["sha"] == json.loads((protocols / "datasets.json").read_text())["fev"]["revision"]
        )
        hashes = {x["rfilename"]: x["lfs"]["sha256"] for x in meta["siblings"] if "lfs" in x}
        for f in paths.values():
            assert hashes[str(f.relative_to(args.root))] == digest(f)
    records = []
    for name in args.tasks or configs:
        index, cfg = configs[name]
        f = paths[cfg["dataset_config"]]
        r = audit(args.repo, cfg, args.root, args.batch_size)
        r.update(
            stream=index, raw=pq.ParquetFile(f).metadata.num_rows, parquet_bytes=f.stat().st_size
        )
        records.append(r)
        print(len(records), name, r["items"], r["dims"], flush=True)
        gc.collect()
    df = pd.DataFrame(records)
    print(df.groupby("pilot").sum(numeric_only=True).T)
    df.to_csv(args.csv, index=False)


if __name__ == "__main__":
    main()
