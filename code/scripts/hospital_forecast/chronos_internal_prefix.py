"""Probe whether the same Chronos-2 checkpoint forecast prefix changes with requested length.

Reproduce on CPU in float32. At the first scheduled test issue for each main site,
take every tenth site in site-code order, and compare the D1 slots of three
load-only calls with identical inputs. This is a mechanistic probe.
"""

import os

import numpy as np
import pandas as pd
import torch
from chronos import BaseChronosPipeline
from windows import LENGTH, OUT

from sense_energy.experiments.zero_shot import _to_array


def run():
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    torch.set_num_threads(2)
    folder = OUT / "main"
    test = pd.read_parquet(folder / "issues.parquet").query("split == 'test' and scheduled")
    keys = test.sort_values(["site", "issue"]).drop_duplicates("site").iloc[::10]
    with np.load(folder / "panel.npz") as archive:
        past = archive["hist"][
            keys["last"].to_numpy()[:, None] + np.arange(1 - LENGTH, 1),
            keys.j.to_numpy()[:, None],
        ]
    steps = (keys["first"] - keys["last"] - 1).to_numpy()[:, None] + np.arange(48)
    if not keys.n.eq(48).all() or steps.max() >= 63:
        raise ValueError(
            "This probe assumes the first D1 test issues use the original 63-step horizon"
        )
    model = BaseChronosPipeline.from_pretrained(
        "amazon/chronos-2",
        revision="29ec3766d36d6f73f0696f85560a422f50e8498c",
        device_map="cpu",
        torch_dtype=torch.float32,
    )
    forecasts = {}
    with torch.inference_mode():
        for horizon in (63, 64, 689):
            q, _ = model.predict_quantiles(
                torch.from_numpy(past[:, None]),
                prediction_length=horizon,
                quantile_levels=[0.1, 0.5, 0.9],
                cross_learning=False,
            )
            median = _to_array(q, torch)[:, :, 1]
            forecasts[horizon] = np.take_along_axis(median, steps, axis=1)
    records = []
    for h in (64, 689):
        dif = np.abs(forecasts[h] - forecasts[63])
        for i, row in enumerate(keys.itertuples(index=False)):
            records.append(
                dict(
                    study="main",
                    site=row.site,
                    issue=row.issue,
                    reference_steps=63,
                    comparison_steps=h,
                    reference_patches=4,
                    comparison_patches=(h + 15) // 16,
                    slots=dif.shape[1],
                    changed_slots=np.count_nonzero(dif[i]),
                    mean_abs_difference_kwh=dif[i].mean(),
                    max_abs_difference_kwh=dif[i].max(),
                    mean_abs_difference_pct_context_mean=100 * dif[i].mean() / past[i].mean(),
                )
            )
    dest = folder / "chronos_internal"
    dest.mkdir(exist_ok=True)
    target = dest / "prefix_probe.csv"
    tmp = target.with_suffix(".tmp")
    pd.DataFrame(records).to_csv(tmp, index=False)
    tmp.replace(target)


if __name__ == "__main__":
    run()
