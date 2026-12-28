"""Use the stored test forecasts of the comparison as the 'issued' scenario, so that they are not run twice."""

import sys

import numpy as np
from run_scenarios import CHRONOS, summary
from scenario_base import HOURS, RAM, panel

from grid import P  # isort: skip

NATIVE = RAM.parent / "sense-rolling-1018-20261221/native"


def main():
    a = panel()
    for model in sys.argv[1:] or CHRONOS:
        for inputs in ("temperature", "solar"):
            folder = RAM / "runs" / f"{model}_{inputs}/issued"
            folder.mkdir(parents=True, exist_ok=True, mode=0o700)
            n = 0
            for b in a["anchors"]:
                source, path = (
                    NATIVE / (CHRONOS[model] + inputs) / str(b) / "00.npz",
                    folder / f"{b}.npz",
                )
                if path.exists() or not source.exists():
                    continue
                with np.load(source) as f:
                    q, p = f["q"][:, :HOURS] / a["scale"][:, None, None], f["p"]
                    assert int(f["origin"]) == b and (model == "chronos2" or np.array_equal(p, P))
                tmp = folder / f"{b}.part.npz"
                np.savez(tmp, **summary(a, int(b), q.astype(float), p, True))
                tmp.replace(path)
                n += 1
            c = [np.nanmean(np.load(f)["crps"], 1) for f in sorted(folder.glob("*.npz"))]
            print(
                model,
                inputs,
                n,
                "reused",
                len(c),
                "files, CRPS %",
                np.nanmean(c, 0).mean() * 100,
                flush=True,
            )


if __name__ == "__main__":
    main()
