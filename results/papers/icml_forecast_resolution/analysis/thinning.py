"""Reduce 64 cached PathFM draws, using no other model. Compare with the untouched 64 and actual observations."""

from concurrent.futures import ThreadPoolExecutor
from zlib import crc32

import numpy as np
from benchmark import inputs
from frequency import empirical, profiles
from operations import evaluate, results
from public_inputs import tasks


def unit(task):
    name, fam, x, q, _, y = inputs(task)
    idx = np.broadcast_to(
        np.random.default_rng(crc32(name.encode()) + 741).permutation(64), x.shape[:2]
    )
    ix = profiles.select_whole(x)
    units = {}
    for m in (8, 16, 32):
        paths = empirical(x, m, idx, extended=True)
        paths["whole"] = np.take_along_axis(x, ix[:, :m, None], axis=1)
        paths["all"] = x
        a = results(name, fam, paths, y)
        for key, v in paths.items():
            if key == "all":
                continue
            loss = profiles.results(v, x, y)
            for k in ("rate_excess", "drift_excess", "level_excess"):
                a["metrics"][key][k] = np.maximum(loss[k], 0)
        # Compare approximation to 64 separately from realised scores.
        units[m] = a
    return units


if __name__ == "__main__":
    with ThreadPoolExecutor(max_workers=5) as pool:
        groups = list(pool.map(unit, tasks()))
    for m in (8, 16, 32):
        rows = [g[m] for g in groups]
        names = ["rate_excess", "drift_excess", "level_excess"]
        approx = [
            dict(
                n=g["n"],
                name=g["name"],
                family=g["family"],
                metrics={
                    k: {i: v.pop(i) for i in names} for k, v in g["metrics"].items() if k != "all"
                },
            )
            for g in rows
        ]
        evaluate.report(
            approx, ["native", "whole", "ecc", "rank", "interval"], f"distance{m}", details=False
        )
        evaluate.report(rows, ["native", "whole", "ecc", "rank", "interval", "all"], f"thin{m}")
