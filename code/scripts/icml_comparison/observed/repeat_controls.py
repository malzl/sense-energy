"""Both electricity panels. Compare native histories to repeating every reading three times."""

import gc
import os
import time

import numpy as np
import pandas as pd
import torch
from common import CONFIGS, OUT, cases, context, crps, repaired
from experiments import boot
from kdd import forecaster


@torch.inference_mode()
def run():
    assert os.environ["CUDA_VISIBLE_DEVICES"] == "0" and torch.cuda.device_count() == 1
    torch.cuda.set_per_process_memory_fraction(
        4.0 * 1024**3 / torch.cuda.get_device_properties(0).total_memory
    )
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision("high")
    data = {s: cases(s) for s in CONFIGS}
    out = []
    t = time.monotonic()
    for model in ["timesfm-2.5", "timesfm-3"]:
        predict = forecaster(model)
        for src, d in data.items():
            coarse, gap = context(d, "early")
            coarse = repaired(coarse)
            losses = []
            for factor in [1, 3]:
                x = np.repeat(coarse, factor, axis=1)
                q = predict(x, (48 + gap) * factor)[:, gap * factor :]
                q = q.reshape(len(x), 48, factor, 9).mean(2)
                losses.append(crps(q, d))
                print(
                    model,
                    src,
                    factor,
                    round(time.monotonic() - t, 1),
                    "peak MB",
                    int(torch.cuda.max_memory_reserved() / 2**20),
                    flush=True,
                )
            z = np.column_stack(losses)
            s, b = boot(z, d["day"], d["j"], d["groups"], draws=3999, seed=6379)
            base, rep = 100 * s.mean(0)
            gain = 100 * (1 - rep / base)
            lo, hi = np.percentile(100 * (1 - b[:, 1] / b[:, 0]), [2.5, 97.5])
            out.append(
                dict(
                    model=model,
                    panel=src,
                    cases=len(z),
                    series=len(s),
                    base=base,
                    repeat=rep,
                    reduction=gain,
                    low=lo,
                    high=hi,
                    series_wins=(s[:, 1] < s[:, 0]).sum(),
                )
            )
            pd.DataFrame(out).to_csv(OUT / "repeat_controls.csv", index=False)
            print(out[-1], flush=True)
        del predict
        gc.collect()
        torch.cuda.empty_cache()


if __name__ == "__main__":
    run()
