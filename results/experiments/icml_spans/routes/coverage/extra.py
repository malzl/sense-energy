"""Fixed historical day forecasts for five additional fev-bench sensitivity tasks.

Read only the pinned local Parquet files. Return no identifiers or covariates.
No model imports, downloads, fitting, extrapolation or changes to target dates.
"""

import hashlib
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

HERE = Path(__file__).resolve().parent
MANIFEST = json.loads((HERE.parents[2] / "icml_public/fev_tasks.json").read_text())
TASKS = {
    # Native steps per day, official windows, number of IDs, SHA-256
    "redset_5T": (288, 10, 118, "022d25f70c67d08935ad08069ac9326c0bc43921030d4e8721ffee4d0aa9cd19"),
    "LOOP_SEATTLE_5T": (
        288,
        10,
        323,
        "fcf531408c45ba5cdc335b034ea92d96ea0249fb3e58c89ffc22604dfc47609a",
    ),
    "bizitobs_l2c_1H": (
        24,
        20,
        1,
        "4326a214144f6178ab7d90a11a520cb7693519753b7c42835781c412c586cbda",
    ),
    "bizitobs_l2c_5T": (
        288,
        20,
        1,
        "73053b5481e97e575bc42080bac6b0c9662f3d3872fd919e2a32791e14108f19",
    ),
    "epf_np": (24, 20, 1, "16c7722e8fc3905cccf3652e2a3982133dc0f7ba99d1c83782fe0a8c84de0a7c"),
}


def cache():
    default = Path.home() / ".cache/huggingface/hub/datasets--autogluon--fev_datasets/snapshots"
    return Path(os.environ.get("FEV_CACHE", default / MANIFEST["revision"]))


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def panel(task):
    """Return metadata, scaled targets and 28 same-day-type paths at each native cutoff.

    Rows follow sorted series, then the official target order, then window.
    The seven BizitObs channels belong to one multivariate record (cluster 0).
    """
    task = task.removeprefix("fev_")
    h, windows, n, digest = TASKS[task]
    cols = [f"target_{k}" for k in range(7)] if task.startswith("bizitobs") else ["target"]
    folder = task if task == "epf_np" else "/".join(task.rsplit("_", 1))
    path = cache() / folder / "train-00000-of-00001.parquet"
    assert sha(path) == digest
    data = pq.read_table(path, columns=["id", "timestamp", *cols], use_threads=False)
    ids = list(map(str, data["id"].to_pylist()))
    assert len(set(ids)) == len(ids) == n
    records, truth, paths = [], [], []
    for cluster, row in enumerate(np.argsort(ids)):
        stamps = data["timestamp"][int(row)].values.to_numpy(False).astype("datetime64[ns]")  # noqa: PD011 (Arrow ListScalar)
        assert np.all(np.diff(stamps) == np.timedelta64(1440 // h, "m"))
        for channel, col in enumerate(cols):
            y = data[col][int(row)].values.to_numpy(False).astype(np.float64)  # noqa: PD011 (Arrow ListScalar)
            assert len(stamps) == len(y) and np.isfinite(y).all() and (y >= 0).all()
            j = cluster * len(cols) + channel
            # The first incomplete day belongs to the context. Keep the end
            # of each series fixed, even if its first target is not midnight.
            for start in range(len(y) - windows * h, len(y), h):
                days = min(start // h, 28)
                assert days >= 5
                past = y[start - days * h : start].reshape(days, h)
                dates = pd.DatetimeIndex(stamps[start - days * h : start : h])
                target = pd.Timestamp(stamps[start])
                assert dates[-1] < target and target - dates[-1] == pd.Timedelta("1d")
                scale = past.mean()
                assert scale > 0
                same = (dates.dayofweek >= 5) == (target.dayofweek >= 5)
                pool = past[same] if np.any(same) else past
                idx = np.floor((np.arange(28) + 0.5) * len(pool) / 28).astype(int)
                records.append((j, cluster, target))
                truth.append(y[start : start + h] / scale)
                paths.append(pool[idx] / scale)
    frame = pd.DataFrame(records, columns=["j", "cluster", "start"])
    starts = frame.pop("start")
    frame["day"] = (starts - starts.min()).dt.days
    frame["b"] = frame.day // 14
    assert len(frame) == n * len(cols) * windows
    assert not frame.duplicated(["j", "day"]).any()
    return frame, np.stack(truth), np.stack(paths)
