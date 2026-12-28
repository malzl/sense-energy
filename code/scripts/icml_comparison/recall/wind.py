"""Common suffix test, with original benchmark and additional nonoverlapping periods."""

import gc
import os
import sys
import time
from pathlib import Path
import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "observed"))
from common import OUT
from kdd import load, forecaster
from forecast_released import make_model

DEST = OUT.parent / "recall"


def pack():
    d = load()
    first = len(d["30T"][1]) - 960
    start = np.r_[first - 18 * 48 * np.arange(11, 0, -1), first + np.arange(10) * 96]
    assert (start % 48 == 46).all() and start.min() >= 46 + 8 * 48 + 768
    x10 = d["10T"][0]
    x30 = d["30T"][0]
    assert np.all(d["30T"][1][start] == d["10T"][1][2 + 3 * start])
    y = x30[:, start[:, None] + np.arange(96)].transpose(1, 0, 2).copy()
    mask = np.isfinite(
        x10[:, 2 + 3 * start[:, None] + np.arange(288)]
        .transpose(1, 0, 2)
        .reshape(len(start), 134, 96, 3)
    ).all(-1)
    y[~mask] = np.nan
    assert np.isfinite(y[-10:]).sum() == 127933
    c = {}
    for f, X in [(1, x30), (3, x10)]:
        values = pd.DataFrame(X.T).ffill().fillna(0.0).to_numpy("f").T
        ix = (start + 1) * f - 1
        hist = values[:, ix[:, None] + np.arange(-768 * f, 0)].transpose(1, 0, 2).copy()
        e = (46 + 48 * 8 + 1) * f - 1
        assert e <= ix.min() - 768 * f
        suffix = values[:, e - 48 * 8 * f : e]
        c["raw" if f == 1 else "t10"] = hist, suffix
    c["r3"] = tuple(np.repeat(x, 3, axis=-1) for x in c["raw"])
    return c, y, start


@torch.inference_mode()
def run():
    assert os.environ["CUDA_VISIBLE_DEVICES"] == "0" and torch.cuda.device_count() == 1
    torch.cuda.set_per_process_memory_fraction(
        7 * 1024**3 / torch.cuda.get_device_properties(0).total_memory
    )
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision("high")
    t = time.monotonic()
    c, y, start = pack()
    print("starts", start)
    for model in sys.argv[1:]:
        predict = forecaster(model) if model.startswith("timesfm-") else make_model(model)
        for hrs in [48, 0, 12, 96, 192] if model.startswith("timesfm-") else [48, 0]:
            for grid in ("r3", "raw", "t10"):
                path = DEST / f"wind-{model}-{grid}-{hrs}.npz"
                if path.exists():
                    continue
                x, suffix = c[grid]
                f = 1 if grid == "raw" else 3
                x = x.copy()
                if hrs:
                    length = 2 * f * hrs
                    x[:, :, -length:] = suffix[:, -length:]
                    assert np.array_equal(x[0, :, -length:], x[-1, :, -length:])
                q = np.concatenate(
                    [
                        predict(u, 96 * f)
                        for u in np.array_split(
                            x.reshape(-1, 768 * f), 1 if model.startswith("timesfm-") else 90
                        )
                    ]
                )
                q = (
                    np.sort(q.astype(float), axis=-1)
                    .reshape(len(start), 134, 96, f, 9)
                    .mean(-2)
                    .astype("f")
                )
                assert np.isfinite(q).all()
                np.savez(path, q=q, y=y, start=start)
                p = q[..., 4]
                obs = np.nanmean(y, 1)
                est = np.nanmean(p, 1)
                for sl in [slice(0, 11), slice(11, None)]:
                    a = np.diff(obs[sl, 48:])
                    b = np.diff(est[sl, 48:])
                    cm = np.corrcoef(b, a)[: len(a), len(a) :]
                    print(
                        path.name,
                        round(time.monotonic() - t, 1),
                        len(a),
                        np.round(
                            [
                                np.nanmean(abs(y[sl] - p[sl])),
                                np.nanmean(cm.diagonal()),
                                sum(cm.argmax(1) == np.arange(len(a))),
                            ],
                            3,
                        ),
                    )
        del predict
        gc.collect()
        torch.cuda.empty_cache()


if __name__ == "__main__":
    run()
