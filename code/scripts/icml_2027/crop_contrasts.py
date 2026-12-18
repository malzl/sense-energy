"""Reproduce the seed-103 development crop pilots and summarize paired changes.

R = early score minus late score on one target. D = R_prior minus R_exposed
on that same target. abs_D takes the absolute value before averaging. A
positive attenuation means D is larger under schedule than under reference.
Estimates weight series equally, with raw pooled case means also supplied.
"""

from __future__ import annotations

import argparse
from itertools import combinations
from pathlib import Path
from unittest.mock import patch

import crops
import exposure
import numpy as np
import pandas as pd
import pyarrow
from experiments import OUT, boot, panel

SEED = 103
LR = 0.0001
SCHEDULES = ("fixed", "random", "rotation")


def verify(raw, day, j, group, path):
    rebuilt = crops.report(day, j, group, raw)
    original = pd.read_csv(path, float_precision="round_trip")
    keys = ["dose", "arm", "ref", "metric", "origin"]
    paired = original.merge(rebuilt, on=keys, validate="one_to_one", suffixes=("_original", "_new"))
    assert len(paired) == len(original) == len(rebuilt)
    errors = []
    for field in ("avg", "baseline"):
        a, b = paired[field + "_original"], paired[field + "_new"]
        np.testing.assert_allclose(a, b, rtol=1e-10, atol=1e-12)
        errors.append(abs(a - b).max())
    print(
        "Verified",
        2 * len(paired),
        "endpoint entries, maximum absolute difference",
        max(errors),
        flush=True,
    )


def summarize(source, day, j, group, raw):
    assert crops.NAMES == [
        "prior_fixed",
        "exact_fixed",
        "prior_random",
        "exact_random",
        "prior_all",
        "exact_all",
    ]
    assert raw.shape == (2, len(day), 6, 2, 4) and np.isfinite(raw).all()
    rows = []
    for dose, vals in zip((4, 16), raw, strict=True):
        # Use the same case order for every signed and absolute comparison.
        rev = vals[:, :, 0, :2] - vals[:, :, 1, :2]
        prior, exposed = rev[:, ::2], rev[:, 1::2]
        diff = prior - exposed
        effects = {}
        for i, schedule in enumerate(SCHEDULES):
            for name, arr in [
                ("R_prior", prior),
                ("R_exposed", exposed),
                ("D", diff),
                ("abs_D", abs(diff)),
            ]:
                effects[name, schedule, "none"] = arr[:, i]
        for i, k in combinations(range(3), 2):
            s, r = SCHEDULES[i], SCHEDULES[k]
            effects["attenuation", s, r] = diff[:, i] - diff[:, k]
            effects["abs_attenuation", s, r] = abs(diff[:, i]) - abs(diff[:, k])
        values = np.stack(list(effects.values()), axis=1)
        site, draws = boot(
            values.reshape(len(day), -1), day, j, group, draws=2000, block=28, seed=9407
        )
        site = site.reshape(-1, len(effects), 2)
        draws = draws.reshape(-1, len(effects), 2)
        lo, hi = np.percentile(draws, [2.5, 97.5], axis=0)
        for k, (contrast, schedule, reference) in enumerate(effects):
            for m, metric in enumerate(["crps", "mae"]):
                v = values[:, k, m]
                w = site[:, k, m]
                rows.append(
                    dict(
                        source=source,
                        seed=SEED,
                        dose=dose,
                        metric=metric,
                        contrast=contrast,
                        schedule=schedule,
                        reference=reference,
                        estimate=w.mean(),
                        low=lo[k, m],
                        high=hi[k, m],
                        case_mean=v.mean(),
                        cases=len(v),
                        series=len(w),
                        groups=len(set(group)),
                        dates=len(set(day)),
                        positive_cases=int((v > 0).sum()),
                        negative_cases=int((v < 0).sum()),
                        positive_series=int((w > 0).sum()),
                        negative_series=int((w < 0).sum()),
                    )
                )
    return pd.DataFrame(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", choices=["sense", "uci"], required=True)
    parser.add_argument("--reference", type=Path, default=OUT)
    parser.add_argument("--out", type=Path, default=OUT)
    args = parser.parse_args()
    source = args.source
    path = args.reference / f"crops_{source}_{SEED}_{LR}.csv"
    if not path.is_file():
        raise FileNotFoundError(path)
    pyarrow.set_cpu_count(3)
    with patch.object(exposure, "panel", lambda source: panel(source, final=False, raw=True)):
        day, j, group, x, scale = exposure.samples(source)
    raw = crops.run(exposure.network(3), x, scale, SEED, LR)
    verify(raw, day, j, group, path)
    table = summarize(source, day, j, group, raw)
    args.out.mkdir(exist_ok=True, parents=True)
    table.to_csv(args.out / f"crop_contrasts_{source}.csv", index=False)
    print(
        table.query("metric=='crps' and dose==16")[
            ["contrast", "schedule", "reference", "estimate", "low", "high"]
        ]
        .round(6)
        .to_string(index=False),
        flush=True,
    )


if __name__ == "__main__":
    main()
