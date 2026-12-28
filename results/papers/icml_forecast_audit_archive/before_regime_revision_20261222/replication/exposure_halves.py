"""Split the equal-exposure comparison by the forecast origin assigned to each date.

In the `balanced` schedule every training date keeps one origin for the whole
fit: half are always forecast at 16:30 and half always at midnight. The pooled
in-sample gap can therefore close because two gaps of opposite sign cancel.
This script reports the gap and the optimism at each origin separately for the
two halves, with the same choice of rate and epoch, the same resampling weights
and the same losses as `comparison_checks.matched`. Existing scores only.
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

import comparison_checks as cc
import grid_summary as gs
import transfer_estimates as est

grid = gs.grid
PLANS = ("early", "balanced")


def losses(src, meta, model, decay):
    """Training and held-out losses at the shared rate and epoch, one row per date."""
    scores = []
    for i, (tr, va, _) in enumerate(meta.masks):
        cr = []
        for plan in PLANS:
            with np.load(grid.pathof(model, src, i, plan, decay), allow_pickle=False) as z:
                assert np.array_equal(z["train"], tr)
                cr.append(z["cr"].astype(float))
        cr = np.stack(cr)
        k, j = cc.shared_selection(cr[:, :, :, va, :].mean((-1, -2)))
        scores.append(cr[:, k, j])
    tr, _, te = np.stack(meta.masks, axis=1)
    scores = np.stack(scores)
    return gs.pooling(scores, tr, 3), gs.pooling(scores, te, 1)


def metrics(z):
    """Columns: training 16:30, training midnight, held-out 16:30, held-out midnight."""
    e, m, ew, mw = np.moveaxis(z, -1, 0)
    return dict(
        train=est.benefit(e, m),
        held=est.benefit(ew, mw),
        gap=est.benefit(ew, mw) - est.benefit(e, m),
        optimism_early=ew - e,
        optimism_midnight=mw - m,
    )


def split(src, meta, model, decay, first):
    t, w = losses(src, meta, model, decay)
    n = len(meta.g)
    x = np.concatenate([t, w], axis=-1)
    assert x.shape == (2, n, 4) and first.shape == (n,) and first.dtype == bool
    groups = {"all": np.ones(n), "at_1630": first.astype(float), "at_midnight": (~first).astype(float)}
    columns = np.concatenate(
        [np.c_[x[p] * h[:, None], h] for p in range(2) for h in groups.values()], axis=1
    )
    # Weighted means of value x membership and of membership; their ratio is the half's mean.
    z = np.vstack([columns.mean(0), est.weighted(meta.g, meta.d, columns)])
    z = z.reshape(len(z), 2, len(groups), 5)
    z = z[..., :4] / z[..., 4:]
    rows, value = [], {}
    for p, plan in enumerate(PLANS):
        for h, name in enumerate(groups):
            value[plan, name] = metrics(z[:, p, h])
    for plan in PLANS:
        a, b = value[plan, "at_1630"], value[plan, "at_midnight"]
        own = (a["optimism_early"] + b["optimism_midnight"]) / 2
        other = (a["optimism_midnight"] + b["optimism_early"]) / 2
        value[plan, "contrast"] = dict(
            gap_difference=a["gap"] - b["gap"],
            own=own,
            other=other,
            own_minus_other=own - other,
        )
    for (plan, name), m in value.items():
        for key, v in m.items():
            assert v.shape == (4000,) and np.isfinite(v).all()
            lo, hi = np.percentile(v[1:], [2.5, 97.5])
            rows.append([src, model, decay, plan, name, key, v[0], lo, hi])
    return rows


def run(sources, dest):
    dest.mkdir(exist_ok=True, parents=True)
    reference = pd.read_csv(dest / "exposure.csv").set_index(["src", "model", "decay", "first"])
    rows = []
    for src in sources:
        meta = gs.metadata(src)
        first = grid.splits(src)[4][50].astype(bool)
        for model in grid.MODELS:
            for decay in grid.DECAYS:
                out = split(src, meta, model, decay, first)
                # The two halves together must return the published estimate and interval.
                ref = reference.loc[(src, model, decay, "early")]
                for _, _, _, plan, name, key, *v in out:
                    if (name, key) == ("all", "gap"):
                        s = "gap_first" if plan == "early" else "gap_second"
                        np.testing.assert_allclose(
                            v, [ref[s], ref[s + "_lo"], ref[s + "_hi"]], rtol=1e-6, atol=1e-6
                        )
                rows.extend(out)
        print(src, "date-origin halves", int(first.sum()), int((~first).sum()), flush=True)
    return pd.DataFrame(
        rows, columns="src model decay schedule half metric value lo hi".split()
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--sources", nargs="+", choices=grid.SOURCES, default=grid.SOURCES)
    p.add_argument("--dest", type=Path, default=grid.OUT.parent / "comparison_checks")
    p.add_argument("--part", default="")
    args = p.parse_args()
    frame = run(args.sources, args.dest)
    frame.to_csv(args.dest / f"exposure_halves{args.part}.csv", index=False, float_format="%.11g")
