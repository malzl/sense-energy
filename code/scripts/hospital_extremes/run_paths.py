"""Chronos-3 forecasts with one temperature path of temperature_paths.py as the only weather input. No model is trained.

    python run_paths.py base|large NAME[:every] ...       writes RAM/runs/<model>_path/<name>/<issue>.npz

Same issues, readings, bank holidays and context as the comparison. Finished issues are skipped.
"""

import sys
import time

import numpy as np
from scenario_base import RAM, panel

HOURS = 336


def main():
    import frozen
    import torch

    torch.set_num_threads(1)
    model, names = sys.argv[1], sys.argv[2:]
    key = {"base": "basetemperature", "large": "temperature"}[model]
    m = frozen.get_model(frozen.SPECS[key][0])
    old, path = frozen.values, {}

    def values(a, k, ids, runs):
        if k != "temp":
            return old(a, k, ids, runs)
        ii = np.minimum(ids, len(a["wall"]) - 1)
        step = a["slotutc"][ii] + (ids - ii) - 48 * runs
        x = path["now"][np.maximum(0, runs), :, step]
        return np.where((runs < 0)[:, None], np.nan, x).astype("f")

    frozen.values = values
    anchors, tic = panel()["anchors"], time.time()
    for word in names:
        name, _, every = word.partition(":")
        folder = RAM / "runs" / f"{model}_path" / name
        folder.mkdir(parents=True, exist_ok=True, mode=0o700)
        todo = [int(b) for b in anchors[:: int(every or 1)] if not (folder / f"{b}.npz").exists()]
        if not todo:
            continue
        path["now"] = np.load(RAM / "paths" / f"{name}.npy", mmap_mode="r")
        a = frozen.setup(key)
        for i, b in enumerate(todo):
            q, daily = frozen.infer(m, a, key, b)
            scale = a["scale"]
            tmp = folder / f"{b}.part.npz"
            np.savez(
                tmp,
                full=(q[:, :HOURS] / scale[:, None, None]).astype("f2"),
                daily=(daily / scale[:, None, None, None]).astype("f2"),
            )
            tmp.replace(folder / f"{b}.npz")
            if i in (0, 9) or i == len(todo) - 1:
                print(
                    time.strftime("%H:%M"),
                    model,
                    name,
                    i + 1,
                    len(todo),
                    round(time.time() - tic),
                    "s",
                    flush=True,
                )


if __name__ == "__main__":
    main()
