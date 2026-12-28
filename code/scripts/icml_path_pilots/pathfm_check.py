"""Validate the saved PathFM paths and run the released empirical scorer on public cases."""

import argparse
import hashlib
import json
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
from panel import PUBLIC, inputs, sources
from pathfm_matched import OUTPUT, N, digest


def official(repo, source, paths, data, *, benchmark_storage=False):
    """Call PathFM score_task on the matched public windows without modifying its code."""
    if source == "sense":
        raise ValueError("The public benchmark does not include SENSE.")
    src = str(Path(repo) / "src/pathfm")
    if src not in sys.path:
        sys.path.insert(0, src)
    from benchmarks.path_scores import score_task

    name = source.replace("__", "/")
    windows = np.unique(data["window"])
    assert np.array_equal(windows, np.arange(len(windows)))
    with np.load(PUBLIC / "data" / (source + ".npz")) as metadata:
        horizon = int(metadata["horizon"])
        seasonality = int(metadata["seasonality"])
    assert paths.shape == (len(data["y"]), N, horizon)
    expected = np.nanmax(data["ctx"][:, -horizon:], axis=1)
    np.testing.assert_array_equal(expected, data["tau"].astype("float32"))
    samples = dict(
        task_name=name,
        num_windows=len(windows),
        quantile_levels=np.arange(1, 10) / 10,
        horizon=horizon,
        seasonality=seasonality,
    )
    statistics = dict(num_windows=len(windows))
    for w in windows:
        take = data["window"] == w
        forecasts = paths[take, :, :, None]
        observations = data["y"][take, :, None]
        if benchmark_storage:
            # Match the per-window cast in PathFM benchmarks/fev_data.py:write_dump.
            forecasts = forecasts.astype(np.float32)
            if np.abs(forecasts).max() <= np.finfo(np.float16).max:
                forecasts = forecasts.astype(np.float16)
            observations = observations.astype(np.float32)
        for key, dst, arr in [
            ("samples", samples, forecasts),
            ("y_true", samples, observations),
            ("seasonal_error", samples, data["se"][take, None]),
            ("tau", statistics, data["tau"][take, None]),
            ("item_ids", samples, data["ids"][take]),
            ("item_ids", statistics, data["ids"][take]),
        ]:
            dst[f"w{w}_{key}"] = arr
    with TemporaryDirectory() as temp:
        fp = Path(temp) / "public_samples.npz"
        fs = Path(temp) / "public_stats.npz"
        np.savez(fp, **samples)
        np.savez(fs, **statistics)
        result = score_task(fp, copula="native", num_paths=N, seed=42, context_stats_path=fs)
    assert len(result["metrics"]) == 6 and np.isfinite(list(result["metrics"].values())).all()
    assert not any(n for metrics in result["exclusions"].values() for n in metrics.values())
    assert result["score_protocol"] == "fps_empirical_v1"
    return result["metrics"]


def check_full(out):
    record = json.loads((out / "manifest_full.json").read_text())["results"]["sense_full"]
    path = out / "sense_full.npy"
    assert digest(path) == record["output_sha256"]
    d = inputs("sense", full=True)
    for key, dtype, tag in [("ids", "<i8", "ids"), ("ctx", "<f4", "context")]:
        h = hashlib.sha256(np.asarray(d[key], dtype=dtype).tobytes()).hexdigest()
        assert h == record[tag + "_sha256"]
    x = np.load(path, mmap_mode="r")
    assert tuple(record["paths"]) == x.shape == (18535, N, 48)
    assert record["gap"] == 15 and x.dtype == np.float32 and np.isfinite(x).all()
    initial = inputs("sense")
    idx = np.searchsorted(d["ids"], initial["ids"])
    np.testing.assert_array_equal(d["ids"][idx], initial["ids"])
    np.testing.assert_array_equal(x[idx], np.load(out / "sense.npy"))
    print("All 18,535 cases verified, initial subset identical.")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--repo", type=Path, required=True)
    parser.add_argument("--out", type=Path, default=OUTPUT)
    parser.add_argument("--full-sense", action="store_true")
    parser.add_argument("--benchmark-storage", action="store_true")
    args = parser.parse_args()
    if args.full_sense:
        return check_full(args.out)
    meta = json.loads((args.out / "manifest.json").read_text())
    rows = []
    for src in sources():
        record = meta["results"][src]
        path = args.out / (src + ".npy")
        assert digest(path) == record["output_sha256"]
        d = inputs(src)
        for key, dtype, tag in [("ids", "<i8", "ids"), ("ctx", "<f4", "context")]:
            h = hashlib.sha256(np.asarray(d[key], dtype=dtype).tobytes()).hexdigest()
            assert h == record[tag + "_sha256"]
        x = np.load(path)
        assert tuple(record["paths"]) == x.shape == (len(d["ids"]), N, d["y"].shape[1])
        assert np.isfinite(x).all() and x.dtype == np.float32
        if src != "sense":
            metrics = official(args.repo, src, x, d, benchmark_storage=args.benchmark_storage)
            rows.append(
                dict(source=src, items=len(x), windows=len(np.unique(d["window"])), **metrics)
            )
        else:
            assert record["gap"] == 15 and x.shape == (2048, 32, 48)
        print(src, len(x), flush=True)
    table = pd.DataFrame(rows)
    assert len(table) == 31 and table["items"].sum() == 7075
    name = "public_storage.csv" if args.benchmark_storage else "public_official.csv"
    table.to_csv(args.out / name, index=False)


if __name__ == "__main__":
    main()
