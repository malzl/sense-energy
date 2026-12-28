"""What training at a single origin costs at every other origin, from the saved 17-origin losses. No new fits.

Not planned: written on 23 December 2026, after all other results were known.
For models trained at 16:30 only or at midnight only, by forecast origin (at = readings after 16:30, -1 is 16:00):
  excess_later, excess_held   CRPS relative to the same model trained at random origins, in per cent
  gain_later                  CRPS removed by fine-tuning, relative to the pretrained weights, in per cent
Over the 17 origins (at = -99):
  link       correlation of excess_later with the share of the optimism at the training origin that is left
  far, peak  excess_later at the far end (midnight or 16:30) and in the worst of the 17 origins, less that at the training origin
All models of a draw share its repetitions, series and periods. Writes aggregates only.
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[4]
sys.path[:0] = [str(ROOT / "code/scripts/icml_comparison" / d) for d in ("recall", "overlap")]
import issue_summary as s  # noqa: E402

OUT = ROOT / "results/experiments/icml_comparison/practice/tables"
ARMS = {"incumbent": 1, "midnight": 16}  # column of the training origin
FOLDER = {"bolt": "issue_bolt", "c2": "issue_c2_exact"}


def excess(z, reference):
    return 100 * (z / reference - 1)


def link(a, b):
    """Correlation over the origins, one per draw."""
    a, b = (v - v.mean(1, keepdims=True) for v in (a, b))
    return (a * b).sum(1) / np.sqrt((a**2).sum(1) * (b**2).sum(1))


def curves(held, inside, later, initial):
    """Draw-wise measures from the losses of every schedule, each of shape (draws, 17)."""
    out = {}
    for arm, own in ARMS.items():
        e = excess(later[arm], later["uniform"])
        r = held[arm] - inside[arm]
        far = 17 - own  # 16:30 and midnight are columns 1 and 16
        out[arm] = {
            "excess_later": e,
            "excess_held": excess(held[arm], held["uniform"]),
            "gain_later": 100 * (1 - later[arm] / initial),
            "link": link(e, r / r[:, [own]]),
            "far": e[:, far] - e[:, own],
            "peak": e.max(1) - e[:, own],
        }
    return out


def main(src, model):
    _, _, _, g, day = s.ft.ordered(src)
    meta = g.repeat(2), day.ravel()
    gf, df = s.ft.later(src)[-2:]
    held, inside, later, orders = {}, {}, {}, {}
    for arm in (*ARMS, "uniform"):
        (a, b, c), _ = s.collect(s.ft.OUT.parent, src, model, arm, len(meta[0]), len(gf), orders)
        inside[arm], held[arm] = np.split(s.estimators(np.concatenate([a, b], 2), *meta), 2, axis=1)
        later[arm] = s.estimators(c, gf, df)
    with np.load(s.ft.OUT.parent / FOLDER[model] / f"{src}-initial.npz") as f:
        x = f["future"].astype(float)
    initial = s.estimators(np.broadcast_to(x, (4, *x.shape)), gf, df)
    rows = []
    for arm, measures in curves(held, inside, later, initial).items():
        for name, z in measures.items():
            for at, v in zip(range(-1, 16), z.T, strict=True) if z.ndim == 2 else [(-99, z)]:
                r = s.statistic(v)
                rows.append([src, model, arm, name, at, *(r[k] for k in ("mean", "lo", "hi", "minimum", "maximum"))])
    OUT.mkdir(parents=True, exist_ok=True)
    d = pd.DataFrame(rows, columns=["src", "model", "arm", "metric", "at", "value", "lo", "hi", "min_run", "max_run"])
    d.to_csv(OUT / f"skill_curves_{src}_{model}.csv", index=False, float_format="%.6g")


if __name__ == "__main__":
    main(*sys.argv[1:3])  # one panel and one model per process
