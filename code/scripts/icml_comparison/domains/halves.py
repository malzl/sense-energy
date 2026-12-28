"""Split the in-sample gap on the eight datasets by the origin a target met first.

Under the alternating schedule a target is trained at one origin in the first
epoch and at the other in the second. After an even number of epochs it has been
seen equally often at both. If alternating removed the gap only on average, the
two halves would keep gaps of opposite sign. Membership is reconstructed from the
seeds of each fit. Existing scores only; no training.
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from panels import OUT, SOURCES, fit, tr  # sets the import path for the modules below
from domain_scores import MODELS, stats
from dual_stats import band, boot
from target_counts import origins

ARMS, EPOCHS = fit.ARMS, fit.EPOCHS
FOLDERS = (OUT, OUT.parent / "families")
STAGES = (*EPOCHS[1:], "selected")


def path(name):
    found = [d / name for d in FOLDERS if (d / name).exists()]
    assert found, name
    return found[0]


def first_origin(train, seed):
    """True where the first epoch of the alternating schedule used the earlier origin."""
    ids = tr.order(train, seed, 64)
    offset = origins(ids, seed, "alternate")
    keep = ids[: len(ids) // 64] >= 0
    out = np.zeros(len(train), bool)
    out[ids[: len(ids) // 64][keep]] = offset[: len(ids) // 64][keep] == 15
    # The second epoch uses the other origin for every target.
    step = len(ids) // 64
    again = ids[step : 2 * step]
    np.testing.assert_array_equal(
        offset[step : 2 * step][again >= 0] == 15, ~out[again[again >= 0]]
    )
    return out


def columns(name, src, arm, n):
    """Per repetition and target: membership counts and count-weighted losses.

    Order: half (first early, first update) x (count, training early, training
    update, held-out early, held-out update).
    """
    res = np.zeros((len(STAGES), 4, n, 2, 5))
    for r in range(4):
        member = np.zeros((n, 2))
        train_loss = np.zeros((len(STAGES), n, 2, 2))
        held = np.zeros((len(STAGES), n, 2))
        for i in range(5):
            train, _, test, seed = tr.split(n, r, i)
            with np.load(path(f"{name}-{src}-{r}-{i}-{arm}.npz")) as f:
                np.testing.assert_array_equal(f["train"], train)
                assert f["seed"] == seed and tuple(f["epochs"]) == EPOCHS
                cr = f["cr"].astype(float)
                best = int(f["best"])
            chosen = np.concatenate([cr[1:], cr[[best]]])
            half = first_origin(train, seed)
            for h, mask in enumerate((train & half, train & ~half)):
                member[:, h] += mask
                train_loss[:, :, h] += chosen * mask[None, :, None]
            held += chosen * test[None, :, None]
        assert (member.sum(1) == 3).all()
        res[:, r, :, :, 0] = member
        res[:, r, :, :, 1:3] = train_loss
        res[:, r, :, :, 3:5] = held[:, :, None] * member[None, :, :, None]
    return res


def benefit(a, b):
    return 100 * (1 - b / a)


def run(models, sources):
    rows = []
    for src in sources:
        meta, _ = stats(src)
        n = len(meta[0])
        for name in models:
            for arm in ARMS:
                x = columns(name, src, arm, n)
                for s, stage in enumerate(STAGES):
                    z = boot(x[s].reshape(4, n, 10), meta).reshape(-1, 2, 5)
                    total = z.sum(1)
                    parts = {"all": total, "first_early": z[:, 0], "first_update": z[:, 1]}
                    gaps = {}
                    for half, v in parts.items():
                        e, m, ew, mw = (v[:, 1:] / v[:, :1]).T
                        gaps[half] = benefit(ew, mw) - benefit(e, m)
                        out = dict(gap=gaps[half], optimism_early=ew - e, optimism_update=mw - m)
                        rows += [[name, src, arm, stage, half, k, *band(q)] for k, q in out.items()]
                    d = gaps["first_early"] - gaps["first_update"]
                    rows.append([name, src, arm, stage, "contrast", "gap", *band(d)])
            print(name, src, flush=True)
    return pd.DataFrame(
        rows, columns="model source arm stage half metric value lo hi min_run max_run".split()
    )


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", default=list(MODELS), choices=MODELS)
    ap.add_argument("--sources", nargs="+", default=list(SOURCES))
    ap.add_argument("--dest", type=Path, required=True)
    a = ap.parse_args()
    run(a.models, a.sources).to_csv(a.dest, index=False, float_format="%.9g")
