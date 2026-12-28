"""Sensitivity to the repetition factor, with all targets at 30-minute resolution."""

import argparse
import gc
import os
import time

import numpy as np
import pandas as pd
import torch
from common import OUT
from experiments import member_crps
from kdd import forecaster, load, prepare


@torch.inference_mode()
def run(n=16):
    assert os.environ["CUDA_VISIBLE_DEVICES"] == "0" and torch.cuda.device_count() == 1
    torch.cuda.set_per_process_memory_fraction(
        4.0 * 1024**3 / torch.cuda.get_device_properties(0).total_memory
    )
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision("high")
    data = prepare(load(), n)
    destination = OUT if n == 16 else OUT.parent / "coupling"
    old, y, _, _, site, window = data["30T", "native"]
    complete = np.isfinite(data["10T", "native"][1].reshape(len(y), -1, 3)).all(-1)
    t = time.monotonic()
    out = []
    for model in ["timesfm-2.5", "timesfm-3"]:
        predict = forecaster(model)
        base = pd.read_csv(OUT / f"kdd_{model}_134.csv")
        for arm, factor in [("native", 1), ("coarse_history", 3)]:
            selected = base[
                (base.arm == arm)
                & (base.freq == ("10T" if factor == 3 else "30T"))
                & base.site.isin(site)
            ]
            selected = selected.set_index(["window", "site"]).loc[
                list(zip(window, site, strict=True))
            ]
            assert np.array_equal(selected.count_coarse, complete.sum(1))
            out.append(
                selected.reset_index()[
                    ["window", "site", "model", "crps_sum", "count_coarse"]
                ].assign(factor=factor)
            )
        for factor in [2, 4]:
            x = np.repeat(old, factor, axis=1)
            q = predict(x, 96 * factor)
            q = q.astype(float).reshape(len(x), 96, factor, 9).mean(2)
            w = np.repeat(q, [3, 2, 2, 2, 2, 2, 2, 2, 3], axis=2)
            cr = member_crps(w, y, axis=2)
            assert np.isfinite(cr[complete]).all()
            out.append(
                pd.DataFrame(
                    dict(
                        window=window,
                        site=site,
                        model=model,
                        crps_sum=np.where(complete, cr, 0).sum(1),
                        count_coarse=complete.sum(1),
                        factor=factor,
                    )
                )
            )
            print(
                model,
                factor,
                round(time.monotonic() - t, 1),
                "peak MB",
                int(torch.cuda.max_memory_reserved() / 2**20),
                flush=True,
            )
            a = pd.concat(out)
            summary = a.groupby(["model", "factor"])[["crps_sum", "count_coarse"]].sum()
            summary["crps"] = summary.crps_sum / summary.count_coarse
            summary.to_csv(destination / "kdd_factors.csv")
            by_window = a.groupby(["model", "factor", "window"])[["crps_sum", "count_coarse"]].sum()
            by_window.to_csv(destination / "kdd_factors_window.csv")
            print(summary.round(3), flush=True)
        del predict
        gc.collect()
        torch.cuda.empty_cache()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--turbines", type=int, default=16, choices=[16, 134])
    run(parser.parse_args().turbines)
