"""Study I: bias of the in-sample backtest against the share of dates trained at each origin. Saved losses only.

Seven configurations of pretrained and small models on two electricity datasets were trained with 0, 10, 30, 50, 70, 90 and
100% of the dates at 16:30 and the others at midnight. Bias = 100 [R(16:30) - R(midnight)] / held-out loss at 16:30, with
R = held-out minus in-sample loss. If each group of dates keeps the same mean difference in optimism at every share, the
difference over all dates is a straight line in the share. The bias divides it by a loss that depends on the share itself,
so the common budget is also reported with one divisor for all shares, the held-out loss at 16:30 after training there only
(metrics `fixed_*`), and with that loss at every share relative to it (`loss_*`). All seven shares use one learning rate and
one number of passes: in each fold those with the lowest validation loss at both origins, averaged over the shares
("common"). Every fixed combination is reported as well, for the bias only.

    python shares.py sense        # or uci
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[4]
sys.path[:0] = [str(ROOT / "code/scripts/icml_comparison/recall")]
import grid_summary as gs  # noqa: E402
import transfer_estimates as est  # noqa: E402

grid = gs.grid
OUT = ROOT / "results/experiments/icml_comparison/practice/tables"
PLANS = {
    0: "late",
    10: "mix10",
    30: "mix30",
    50: "balanced",
    70: "mix70",
    90: "mix90",
    100: "early",
}
W = np.array(list(PLANS)) / 100
INNER = [k for k, s in enumerate(PLANS) if s not in (0, 100)]


def losses(src, meta, model, decay):
    """In-sample and held-out losses, settings x shares x dates x (16:30, midnight). Setting 0 is the common budget."""
    folds, picked = [], []
    for i, (tr, va, _) in enumerate(meta.masks):
        cr = []
        for plan in PLANS.values():
            with np.load(grid.pathof(model, src, i, plan, decay), allow_pickle=False) as z:
                assert np.array_equal(z["train"], tr) and np.array_equal(z["val"], va)
                cr.append(z["cr"].astype(float))
        cr = np.stack(cr)[:, :, 1:]  # shares x rates x passes x dates x origins
        v = cr[:, :, :, va].mean((0, 3, 4))
        k, e = np.unravel_index(np.where(np.isfinite(v), v, np.inf).argmin(), v.shape)
        picked.append((10.0 ** -grid.RATES[k], grid.EPOCHS[1 + e]))
        flat = cr.reshape(len(PLANS), -1, *cr.shape[3:]).swapaxes(0, 1)
        folds.append(np.concatenate([cr[None, :, k, e], flat]))
    tr, _, te = np.stack(meta.masks, axis=1)
    x = np.stack(folds)
    ok = np.isfinite(x).all((0, 2, 3, 4))  # the highest rate diverges for some models
    x = x[:, ok]
    return gs.pooling(x, tr, 3), gs.pooling(x, te, 1), ok, picked


def bias(inn, out):
    r = out - inn
    return 100 * (r[..., 0] - r[..., 1]) / out[..., 0]


def band(z):
    return [z[0], *np.percentile(z[1:], [2.5, 97.5], axis=0)]


def summary(b):
    """b: draws x shares. The line through both outer shares, deviations from it and the two terms it implies."""
    line = b[:, [0]] + (b[:, [-1]] - b[:, [0]]) * W
    out = {f"bias_{s}": b[:, k] for k, s in enumerate(PLANS)}
    out |= {f"off_{s}": (b - line)[:, k] for k, s in enumerate(PLANS) if k in INNER}
    out["distance"], out["size"] = (b[:, -1] - b[:, 0]) / 2, (b[:, -1] + b[:, 0]) / 2
    out["mean_off"] = np.abs(b - line)[:, INNER].mean(1)
    at = list(PLANS).index(70)
    out["left_70"], out["line_70"] = 100 * b[:, at] / b[:, -1], 100 * line[:, at] / b[:, -1]
    return out


def one_divisor(z):
    """z: draws x shares x 4. The difference in optimism over one loss, its line, and the held-out loss at 16:30 by share."""
    r, first = z[..., 2:] - z[..., :2], z[:, -1:, 2]
    f = 100 * (r[..., 0] - r[..., 1]) / first
    off = f - (f[:, [0]] + (f[:, [-1]] - f[:, [0]]) * W)
    out = {f"fixed_{s}": f[:, k] for k, s in enumerate(PLANS)}
    out |= {f"fixed_off_{s}": off[:, k] for k, s in enumerate(PLANS) if k in INNER}
    out |= {f"loss_{s}": 100 * (z[..., 2] / first)[:, k] for k, s in enumerate(PLANS)}
    out["fixed_mean_off"] = np.abs(off)[:, INNER].mean(1)
    out["fixed_rel_off"] = 100 * out["fixed_mean_off"] / (f[:, -1] - f[:, 0])
    out["fixed_ends"] = (f[:, -1] + f[:, 0]) / 2
    return out, first


def main(src):
    meta = gs.metadata(src)
    _, _, _, seventy, others, *_ = grid.splits(src)
    assign = {**others, 70: seventy}  # 1 where a date is trained at 16:30
    for share, a in assign.items():
        assert abs(100 * a.mean() - share) < 1, (share, a.mean())
    rows = []
    for model in grid.MODELS:
        for decay in grid.DECAYS:
            inn, out, ok, picked = losses(src, meta, model, decay)
            names = ["common", *(f"{10.0**-r:g}x{e}" for r in grid.RATES for e in grid.EPOCHS[1:])]
            names = [n for n, u in zip(names, ok, strict=True) if u]
            x = np.concatenate([inn, out], -1)  # settings x shares x dates x 4
            n = x.shape[2]
            flat = np.moveaxis(x, 2, 0).reshape(n, -1)
            z = np.vstack([flat.mean(0), est.weighted(meta.g, meta.d, flat)]).reshape(
                -1, *x.shape[:2], 4
            )
            b = bias(z[..., :2], z[..., 2:])
            for s, name in enumerate(names):
                rows += [
                    [src, model, decay, name, "all", k, *band(v)]
                    for k, v in summary(b[:, s]).items()
                ]
            fixed, first_loss = one_divisor(z[:, 0])
            rows += [[src, model, decay, "common", "all", k, *band(v)] for k, v in fixed.items()]
            # dates by their own origin, at the common budget only
            for k, share in enumerate(PLANS):
                if share in (0, 100):
                    continue
                first = np.asarray(assign[share]).astype(bool)
                for group, m in (("at_1630", first), ("at_midnight", ~first)):
                    y = np.c_[x[0, k] * m[:, None], m]
                    y = np.vstack([y.mean(0), est.weighted(meta.g, meta.d, y)])
                    y = y[:, :4] / y[:, 4:]
                    r = y[:, 2:] - y[:, :2]
                    pair = bias(y[:, :2], y[:, 2:]), 100 * (r[:, 0] - r[:, 1]) / first_loss[:, 0]
                    rows += [
                        [src, model, decay, "common", group, f"{n}_{share}", *band(v)]
                        for n, v in zip(("bias", "fixed"), pair, strict=True)
                    ]
            print(src, model, decay, "rate and passes per fold", picked, flush=True)
    d = pd.DataFrame(
        rows, columns=["src", "model", "decay", "setting", "dates", "metric", "value", "lo", "hi"]
    )
    d.to_csv(OUT / f"shares_{src}.csv", index=False, float_format="%.6g")


if __name__ == "__main__":
    main(sys.argv[1])
