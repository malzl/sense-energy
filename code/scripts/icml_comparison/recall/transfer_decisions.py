"""Reconstruct decisions for the existing model, then evaluate on later dates.

The earlier record scores alone determine the choice. Count both kinds of
disagreement with the lower mean loss on subsequent dates. Output aggregates only.
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

import forecast_transfer as ft
from application import weights
from transfer_groups import grouped, losses


def policy(src):
    _, _, j, _, _ = ft.ordered(src)
    _, jf, _, cluster, day = ft.later(src)
    ids, index = np.unique(jf, return_inverse=True)
    np.testing.assert_array_equal(np.unique(j), ids)
    base = losses(src, "incumbent", ft.REPEATS)
    future = base["future"]
    means = grouped(jf, future)[1:]
    assert not np.any(means[:, 1] == means[:, 0])
    update = means[:, 1] < means[:, 0]
    alternatives = {}
    for k in ("train", "test"):
        earlier = grouped(j.repeat(2), base[k])[1:]
        assert not np.any(earlier[:, 1] == earlier[:, 0])
        alternatives[k] = earlier[:, 1] < earlier[:, 0]
    alternatives["all"] = np.ones(len(ids), dtype=bool)
    alternatives["none"] = np.zeros(len(ids), dtype=bool)
    records = []
    for rule, chosen in alternatives.items():
        realized = np.where(chosen[index], future[:, 1], future[:, 0])
        v = np.column_stack([future[:, 0], realized])
        draws = np.vstack([v.mean(0), weights(cluster, day, v)])
        gain = 100 * (1 - draws[:, 1] / draws[:, 0])
        lo, hi = np.percentile(gain[1:], [2.5, 97.5])
        records.append(
            {
                "src": src,
                "rule": rule,
                "n": len(ids),
                "chose_midnight": int(chosen.sum()),
                "later_midnight": int(update.sum()),
                "improved": int((chosen & update).sum()),
                "missed": int((~chosen & update).sum()),
                "worsened": int((chosen & ~update).sum()),
                "kept_correctly": int((~chosen & ~update).sum()),
                "later_score": realized.mean(),
                "reduction": gain[0],
                "lo": lo,
                "hi": hi,
            }
        )
    return records


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--sources", nargs="+", choices=ft.SOURCES, default=list(ft.SOURCES)
    )
    ap.add_argument("--dest", type=Path, default=ft.OUT / "tables")
    args = ap.parse_args()
    args.dest.mkdir(exist_ok=True, parents=True)
    rows = pd.DataFrame(row for src in args.sources for row in policy(src))
    rows.to_csv(args.dest / "transfer_decisions.csv", index=False, float_format="%.11g")
    print(rows.round(2).to_string(index=False))
