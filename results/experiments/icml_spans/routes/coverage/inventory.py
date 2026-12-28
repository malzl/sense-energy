"""Audit the local fev-bench release without fitting, forecasting or downloads."""

import argparse
import hashlib
import os
import re
import sys
from pathlib import Path

os.environ.update(
    HF_HUB_OFFLINE="1",
    HF_DATASETS_OFFLINE="1",
    HF_HUB_DISABLE_TELEMETRY="1",
    OPENBLAS_NUM_THREADS="1",
    OMP_NUM_THREADS="1",
    MKL_NUM_THREADS="1",
    SPANS_SLOTS="48",
)
import datasets
import extra
import fev
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import yaml

HERE = Path(__file__).resolve().parent
SPANS = HERE.parents[1]
sys.path.insert(0, str(SPANS))
from fev_peaks import panel as historical_panel  # noqa: E402

MANIFEST = extra.MANIFEST
MINUTES = {"min": 1, "5min": 5, "10min": 10, "15min": 15, "30min": 30, "h": 60}
ROLES = {
    "redset_5T": "resolution sensitivity",
    "LOOP_SEATTLE_5T": "traffic sensitivity",
    "epf_np": "price sensitivity",
    "bizitobs_l2c_1H": "multivariate sensitivity",
    "bizitobs_l2c_5T": "multivariate sensitivity",
    "SZ_TAXI_15T": "interpolation sensitivity",
}


def raw(scalar):
    return scalar.values.to_numpy(False)  # noqa: PD011 (Arrow ListScalar)


def matrix(table, names, dtype):
    return np.stack(
        [raw(row) for values in zip(*(table[c] for c in names), strict=True) for row in values]
    ).astype(dtype)


def check_extra(task, values, start, windows):
    """Independently compare each output to the original daily panel generator."""
    frame, y, paths = extra.panel(task.dataset_config)
    channels = len(task.target_columns)
    cursor = 0
    for meta, actual, _, history, _, _ in historical_panel(values, start, windows, False):
        batch = slice(cursor, cursor + windows)
        np.testing.assert_array_equal(y[batch], actual)
        np.testing.assert_array_equal(paths[batch], history)
        meta["cluster"] = meta.j // channels
        pd.testing.assert_frame_equal(
            frame.iloc[batch].reset_index(drop=True), meta[frame.columns], check_dtype=False
        )
        cursor += windows
    assert cursor == len(frame)


def native(task, path):
    """Check all target slots and cutoffs against the splitter used by fev.Task."""
    name, h, w = task.dataset_config, task.horizon, task.num_windows
    cols = task.target_columns
    assert task.cutoffs == list(range(-h * w, 0, h))
    assert task.generate_univariate_targets_from is None and task.max_context_length is None
    data = pq.read_table(path, columns=["id", "timestamp", *cols], use_threads=False)
    ids = list(map(str, data["id"].to_pylist()))
    assert len(set(ids)) == len(ids)
    data = data.take(np.argsort(ids)).replace_schema_metadata()
    dataset = datasets.Dataset(data)
    # Use native positions relative to each series end, with no midnight alignment.
    expected, series, timestamps, past_min, missing, negative, bad = [], [], [], [], 0, 0, 0
    for i in range(len(data)):
        t = raw(data["timestamp"][i]).astype("datetime64[ns]")
        assert np.all(np.diff(t) == np.timedelta64(1440 // h, "m"))
        timestamps.append(t[-h * w :].reshape(w, h))
        dates = pd.DatetimeIndex(t[len(t) % h :: h])
        for col in cols:
            y = raw(data[col][i]).astype("<f8")
            assert len(y) == len(t)
            observed = y[: -h * w]
            missing += int((~np.isfinite(observed)).sum())
            negative += int((observed < 0).sum())
            a = y[len(y) % h :].reshape(-1, h)
            expected.append(a[-w:])
            series.append((a, dates))
            valid = np.flatnonzero((np.isfinite(a) & (a >= 0)).all(axis=1))
            for j in range(len(a) - w, len(a)):
                before = valid[valid < j][-28:]
                past_min.append(len(before))
                bad += int(len(before) < 5 or a[before].mean() <= 0)
    expected = np.stack(expected)
    t = np.stack(timestamps)
    for wi, cutoff in enumerate(task.cutoffs):
        # Same fev 0.10.0 function, exactly the declared cutoff, no remote access.
        past, truth = fev.utils.past_future_split(
            dataset,
            task.timestamp_column,
            cutoff,
            h,
            task.min_context_length,
            task.max_context_length,
        )
        actual = truth.data.table
        assert past.data.table["id"].to_pylist() == actual["id"].to_pylist() == sorted(ids)
        np.testing.assert_array_equal(matrix(actual, ["timestamp"], "datetime64[ns]"), t[:, wi])
        np.testing.assert_array_equal(matrix(actual, cols, "<f8"), expected[:, wi])
        last = np.array([raw(a)[-1] for a in past.data.table["timestamp"]], dtype="datetime64[ns]")
        np.testing.assert_array_equal(last + np.timedelta64(1440 // h, "m"), t[:, wi, 0])
        del past, truth, actual
    digest = hashlib.sha256(expected.astype("<f8").tobytes()).hexdigest()
    if name in MANIFEST["tasks"]:
        ref = MANIFEST["tasks"][name]
        assert ref["target_sha256"] == digest and ref["series"] == len(data)
        assert ref["sha256"] == extra.sha(path)
    if name in extra.TASKS:
        check_extra(task, series, pd.Timestamp(t.min()), w)
    return dict(
        cases=len(expected) * w,
        first_target=pd.Timestamp(t.min()).isoformat(),
        last_target=pd.Timestamp(t.max()).isoformat(),
        first_cutoff_count=len(np.unique(t[:, 0, 0])),
        history_negative=negative,
        history_nonfinite=missing,
        min_prior_days=min(past_min),
        invalid_history_cases=bad,
        test_negative=int((expected < 0).sum()),
        test_nonfinite=int((~np.isfinite(expected)).sum()),
        all_zero_cases=int((expected == 0).all(-1).sum()),
        tied_max_cases=int(((expected == expected.max(-1, keepdims=True)).sum(-1) > 1).sum()),
        target_sha256=digest,
    )


def inventory(yaml_file):
    assert fev.__version__ == "0.10.0" and extra.sha(yaml_file) == MANIFEST["yaml_sha256"]
    specs = yaml.safe_load(yaml_file.read_text())["tasks"]
    assert len(specs) == 100
    root = extra.cache()
    text = (root / "README.md").read_text()
    card = yaml.safe_load(text.split("---")[1])
    configs = {x["config_name"]: x["data_files"][0]["path"] for x in card["configs"]}
    sizes = {x["config_name"]: x["download_size"] for x in card["dataset_info"]}
    freq = {k: v.strip() for k, v in re.findall(r"\| `([^\n`]+)`\s*\| ([^|]+)\|", text)}
    rows = []
    overlap = {}
    for spec in specs:
        task = fev.Task(**spec)
        name = task.dataset_config
        if name in MANIFEST["tasks"]:
            assert spec == MANIFEST["tasks"][name]["config"]
        [file] = root.glob(configs[name])
        size_match = file.stat().st_size == sizes[name]
        h = task.horizon
        dt = MINUTES.get(freq[name], 0)
        fits = dt * h == 1440 and all((60 * hours) % dt == 0 for hours in (2, 4, 6))
        row = dict(
            task=task.task_name,
            dataset=name,
            frequency=freq[name],
            horizon=h,
            windows=task.num_windows,
            targets=len(task.target_columns),
            items=pq.ParquetFile(file).metadata.num_rows,
            one_day=fits,
            original_manifest=name in MANIFEST["tasks"],
            card_size_match=size_match,
            source_sha256=extra.sha(file),
        )
        status = "other horizon"
        if fits:
            assert size_match
            print("Checking", name, flush=True)
            row.update(native(task, file))
            if row["test_negative"] or row["test_nonfinite"]:
                status = "signed or missing test target"
            elif row["history_negative"]:
                status = "signed history"
            elif row["invalid_history_cases"]:
                status = "insufficient history"
            else:
                status = "eligible"
            if name.startswith("redset_"):
                overlap[name] = set(pq.read_table(file, columns=["id"])["id"].to_pylist())
        row["status"] = status
        row["role"] = ROLES.get(name, "original" if row["original_manifest"] else "")
        rows.append(row)
    out = pd.DataFrame(rows).convert_dtypes()
    assert set(out.query("status=='eligible'").dataset) == set(extra.TASKS) | set(MANIFEST["tasks"])
    assert out.task.is_unique
    out.to_csv(HERE / "tasks.csv", index=False)
    print(out.groupby("status").size())
    print("Redset shared series", len(set.intersection(*overlap.values())))


def samples(root):
    """Check archived arrays locally. No series, dates, paths or model weights exported."""
    if (
        extra.sha(root / "model/model.safetensors")
        != "69ad3b4b9ed31677e09b54c5acde2a1fb3e6c2e4021ecd4fd6f36905970c01d2"
    ):
        raise ValueError("Unexpected PathFM weights")
    rows = []
    for task, folder, count in (
        ("nhs", "samples", 1540),
        ("electricity", "electricity", 1280),
        ("redset", "redset", 1866),
    ):
        seen = 0
        for path in sorted((root / folder).glob("batch*.npy")):
            assert path.stem == f"batch{seen:04d}"
            x = np.load(path, allow_pickle=False)
            assert x.shape == (min(20, count - seen), 28, 48) and np.isfinite(x).all()
            seen += len(x)
        assert seen == count
        rows.append(dict(model="PathFM-125M", panel=task, cases=seen, paths=28, steps=48))
    pd.DataFrame(rows).to_csv(HERE / "samples.csv", index=False)
    for family in ("timesfm3", "chronos2"):
        files = sorted(SPANS.parent.glob(f"poc*/forecasts_{family}*.parquet"))
        for path in files:
            schema = pq.ParquetFile(path).schema.names
            assert {"point", *(f"q{k}" for k in range(10, 100, 10))} <= set(schema)
        print(family, len(files), "point and decile tables")
    print("Raw samples verified", sum(row["cases"] for row in rows))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--tasks", type=Path, required=True, help="Local copy of the exact official fev-bench YAML"
    )
    parser.add_argument("--paths", type=Path, help="Authorised PathFM archive, optional")
    args = parser.parse_args()
    inventory(args.tasks)
    if args.paths:
        samples(args.paths)
