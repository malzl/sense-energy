"""Pairwise effects on predictive scores. Use every eligible original comparison."""

import os
import sys
from pathlib import Path

os.environ.update(
    CUDA_VISIBLE_DEVICES="", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1"
)
import numpy as np
from certificate import pairwise

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE.parents[1]))
import combine_paths as cp
from streams import LEVELS, hospital, public, quantiles

cp.HERE = HERE


def score(g):
    x = g["path"]
    n = x.shape[1]
    sel = g["subset"]
    y = g["y"][sel]
    parts = g["q"][sel, : y.shape[1]]
    q = quantiles(parts, n)
    low = int(np.argmin(abs(LEVELS - 0.05)))
    high = int(np.argmin(abs(LEVELS - 0.95)))
    clipped = q.clip(parts[:, None, :, low], parts[:, None, :, high])

    def metrics(p):
        if g["source"] == "SENSE":
            p = p.clip(min=0)

        def derivatives(a):
            d = np.diff(a, axis=-1)
            return np.stack(
                [
                    np.abs(d).max(-1),
                    d.max(-1),
                    -d.min(-1),
                    a.max(-1),
                    a.mean(-1),
                    np.abs(d).mean(-1),
                ],
                axis=-1,
            )

        s = cp.crps(derivatives(p), derivatives(y))
        return dict(
            ramp=s[:, 0],
            rise=s[:, 1],
            fall=s[:, 2],
            peak=s[:, 3],
            mean=s[:, 4],
            variation=s[:, 5],
            individual=cp.crps(p, y).mean(1),
        )

    out = {"PathFM": metrics(x)}
    for label, q0 in [("Full", q), ("Capped", clipped)]:
        start = cp.exact(x, q0)
        reversed_order = pairwise(x[:, ::-1], start[:, ::-1], sweeps=2)
        direct = pairwise(x, cp.assign(x, q0), sweeps=2)
        out[label + " ranks"] = metrics(cp.assign(x, q0))
        out[label + " columns"] = metrics(start)
        out[label + " pairs"] = metrics(pairwise(x, start, sweeps=2))
        out[label + " reversed"] = metrics(reversed_order)
        out[label + " direct pairs"] = metrics(direct)
        out[label + " five sweeps"] = metrics(pairwise(x, start, sweeps=5))
    return dict(
        name=g["name"],
        source=g["source"],
        group=g["group"],
        dates=g["dates"][sel],
        metrics=out,
        draws=n,
    )


if __name__ == "__main__":
    for stream in [public, hospital]:
        cp.report([score(g) for g in stream()])
