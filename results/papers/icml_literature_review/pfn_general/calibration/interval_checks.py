"""Repeat the interval update with different ensemble sizes, grids and cases."""

from concurrent.futures import ThreadPoolExecutor
from zlib import crc32

import numpy as np
from benchmark import inputs
from intervals import one, report
from public_inputs import tasks
from streams import LEVELS, hospital, public


def size(task):
    name, fam, x, q, _, y = inputs(task)
    v = x[:, np.random.default_rng(crc32(name.encode()) + 741).permutation(64)]
    rows = {}
    for n in [16, 32, 64]:
        if n != 32:
            rows[str(n)] = one(v[:, :n], q[:, 0], LEVELS, y, fam, name)
        rows[f"cap_{n}"] = one(v[:, :n], q[:, 0, :, 3:-3], LEVELS[3:-3], y, fam, name)
    return rows


if __name__ == "__main__":
    refs = ["native", "rank", "pairs", "project", "filter"]
    with ThreadPoolExecutor(max_workers=4) as executor:
        out = list(executor.map(size, tasks()))
    for key in out[0]:
        report([d[key] for d in out], refs, "public_intervals_" + key)
    report(
        [
            one(g["path"], g["q"][:, : g["y"].shape[1]], LEVELS, g["y"], g["group"], g["name"])
            for g in public()
        ],
        refs,
        "original_intervals",
    )
    a = []
    for g in hospital():
        i = g["subset"]
        a.append(
            one(
                g["path"],
                g["q"][i, :48, 3:-3],
                LEVELS[3:-3],
                g["y"][i],
                g["group"],
                dates=g["dates"][i],
            )
        )
    report(a, refs, "nhs_intervals_cap")
