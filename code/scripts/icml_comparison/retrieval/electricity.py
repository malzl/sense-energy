"""Reissue five public electricity panels, matching endpoint and weekday."""

import gc
import os
import sys
import time
from pathlib import Path

os.environ.update(HF_HUB_OFFLINE="1", HF_HUB_DISABLE_TELEMETRY="1")
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "observed"))
from common import OUT
from kdd import DATA, forecaster
from proenfo import SOURCES, prepare

DEST = OUT.parent / "retrieval"


def historical(src):
    n, weeks = SOURCES[src]
    d = pq.read_table(DATA.parent / src, columns=["id", "timestamp", "target"])
    d = d.to_pandas().sort_values("id")
    ts = pd.DatetimeIndex(d.timestamp.iloc[0])
    a = np.stack(d.target).astype("f")
    origin = len(ts) - 168 * weeks
    # All reference weeks end at least 21 days before the first forecast.
    # Index -4 supplies the last two days of the fixed common suffix.
    starts = origin - np.arange(82, 3, -1) * 168
    assert starts.min() >= 0 and starts[-1] + 168 <= origin - 384
    assert (ts[starts].weekday == ts[origin].weekday()).all()
    assert (ts[starts].hour == ts[origin].hour).all()
    ref = a[:, starts[:, None] + np.arange(168)].transpose(1, 0, 2)
    if not np.isfinite(ref).all():
        # Older archives can omit hours. Move any incomplete reference week
        # further into the past without changing the observation clock.
        starts = origin - np.arange(origin // 168, 3, -1) * 168
        ref = a[:, starts[:, None] + np.arange(168)].transpose(1, 0, 2)
        keep = np.isfinite(ref).all((1, 2))
        assert keep[-1]
        ref = ref[keep][-79:]
    assert ref.shape == (79, n, 168) and np.isfinite(ref).all()
    return ref[:26], ref[26:78], ref[-1, :, -48:]


@torch.inference_mode()
def main():
    assert os.environ["CUDA_VISIBLE_DEVICES"] == "0" and torch.cuda.device_count() == 1
    torch.cuda.set_per_process_memory_fraction(
        5 * 1024**3 / torch.cuda.get_device_properties(0).total_memory
    )
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision("high")
    data = prepare()
    suffix = np.empty((len(data["x"]), 48), "f")
    for src in SOURCES:
        idx = data["source"] == src
        suffix[idx] = historical(src)[2][data["series"][idx]]
    DEST.mkdir(parents=True, exist_ok=True)
    start = time.monotonic()
    for model in ["timesfm-2.5", "timesfm-3"]:
        predict = forecaster(model)
        for hrs in (48, 0):
            context = data["x"].copy()
            if hrs:
                context[:, -48:] = suffix
            coarse = context.reshape(570, 128, 3).mean(-1, dtype=float).astype("f")
            for name, x, r in [("r3", np.repeat(coarse, 3, axis=1), 3),
                               ("raw", coarse, 1), ("t1", context, 3)]:
                path = DEST / f"electricity-{model}-{name}-{hrs}.npz"
                if path.exists():
                    continue
                q = predict(x, 56 * r).reshape(570, 56, r, 9)
                assert np.isfinite(q).all()
                p = q[..., 4].mean(2, dtype=float)
                np.savez(path, forecast=p)
                print(path.name, round(time.monotonic()-start, 1), "s, peak",
                      round(torch.cuda.max_memory_reserved()/2**20), "MiB", flush=True)
        del predict
        gc.collect()
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
