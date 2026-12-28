"""Chronological splits of the 64 cached PathFM cases for each public FEV task.

Run directly to check the selected outcomes against raw FEV and record the dates.
The cutoff maximises the smaller group, then retained cases, then favours the
earlier date. Selection uses timestamps only, separately for each task.
"""

import csv
import io
import os
import tarfile
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc

EXPERIMENTS = Path(__file__).resolve().parents[3] / "results/experiments"
DATA = EXPERIMENTS / "icml_scout/public/data"
CACHE = Path(os.environ.get("CALPUBLIC", "/tmp/sense_cal_public_1218"))
RAW = Path.home() / ".cache/huggingface/datasets/autogluon___fev_datasets"
REVISION = "d3e7e720f4158eab03ebcb021f1cce779cd92acc"
LOG = EXPERIMENTS / "icml_routes/fev_split.txt"


def _specs():
    # This submission includes the FEV window parameters as well as the task IDs.
    archive = EXPERIMENTS / "icml_comparison/observed/fev-6bd7352.tar.gz"
    with tarfile.open(archive) as tar:
        rows = tar.extractfile("benchmarks/fev_bench/results/chronos-3-base.csv")
        return {
            r["task_name"].replace("/", "__"): r for r in csv.DictReader(io.TextIOWrapper(rows))
        }


def _dates(path, spec, verify):
    with np.load(CACHE / f"paths_{path.name}") as cache:
        sel = cache["sel"]
    with np.load(path) as data:
        windows = data["window"]
        horizon = int(data["horizon"])
        if verify:
            y = data["y"][sel]
    assert horizon == int(spec["horizon"]) == int(spec["window_step_size"])
    assert len(windows) == int(spec["num_forecasts"])
    assert sel.shape == (64,) and np.unique(sel).size == 64
    assert np.all((sel >= 0) & (sel < len(windows)))
    n_windows = int(spec["num_windows"])
    assert int(spec["initial_cutoff"]) == -n_windows * horizon

    # Arrow memory maps let us use list offsets and only touch selected slices.
    folder = RAW / spec["dataset_config"] / "0.0.0" / REVISION
    with pa.memory_map(str(folder / "fev_datasets-train.arrow"), "r") as source:
        table = pa.ipc.open_stream(source).read_all()
        clock = table[spec["timestamp_column"]]
        lengths = pc.list_value_length(clock).to_numpy()
        # fev.Task sorts string IDs, then filters short series at each cutoff.
        ids = table[spec["id_column"]].cast(pa.string())
        order = pc.sort_indices(ids).to_numpy()
        dates = np.empty((64, horizon), dtype="datetime64[ms]")
        offset = 0
        for w in range(n_windows):
            cut = lengths - (n_windows - w) * horizon
            valid = order[cut[order] >= int(spec["min_context_length"])]
            assert np.all(windows[offset : offset + len(valid)] == w)
            for i in np.flatnonzero(windows[sel] == w):
                row = int(valid[sel[i] - offset])
                start = int(cut[row])
                dates[i] = clock[row].values.slice(start, horizon).to_numpy()
                if verify:
                    values = table[spec["target"]][row].values.slice(start, horizon)
                    np.testing.assert_array_equal(values.to_numpy(zero_copy_only=False), y[i])
            offset += len(valid)
        assert offset == len(windows)
    assert not np.isnat(dates).any() and np.all(dates[:, 1:] > dates[:, :-1])
    return dates[:, 0], dates[:, -1]


def _partition(start, end):
    best = None
    score = (0, 0)
    for boundary in np.unique(start):
        train, test = end < boundary, start >= boundary
        n, m = train.sum(), test.sum()
        if min(n, m) >= 8 and (min(n, m), n + m) > score:
            best = train, test
            score = min(n, m), n + m
    return best


def _build(verify=False):
    specs = _specs()
    files = sorted(DATA.glob("*.npz"))
    assert len(files) == 31
    out = {}
    lines = ["task train test dropped train_first train_last test_first test_last"]
    for path in files:
        name = path.stem
        start, end = _dates(path, specs[name], verify)
        masks = _partition(start, end)
        if masks is None:
            span = np.datetime_as_string([start.min(), end.max()], unit="s")
            lines.append(
                f"{name} 0 0 64 omitted (targets {span[0]} to {span[1]}, no split with 8 per side)"
            )
            continue
        train, test = masks
        assert end[train].max() < start[test].min()
        out[name] = masks
        dates = (start[train].min(), end[train].max(), start[test].min(), end[test].max())
        counts = f"{train.sum()} {test.sum()} {(~(train | test)).sum()}"
        lines.append(
            f"{name} {counts} " + " ".join(np.datetime_as_string(d, unit="s") for d in dates)
        )
    train_count, test_count = np.asarray(list(out.values())).sum(axis=(0, 2))
    lines.append(
        f"Retained {len(out)} of {len(files)} tasks, {train_count} train and {test_count} test cases"
    )
    return out, lines


def splits():
    """Return {task_stem: (train_mask, test_mask)} in cached sel order."""
    return _build()[0]


if __name__ == "__main__":
    _, report = _build(verify=True)
    text = "\n".join(report) + "\n"
    print(text, end="")
    LOG.parent.mkdir(parents=True, exist_ok=True)
    LOG.write_text(text)
