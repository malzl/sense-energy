"""Optimism predicted from one fit against optimism measured by cross-fitting, for 24 cases.

Prediction at origin t after E passes: rate * sum over passes of w * <grad S(t), grad l(s)/(sqrt v + eps)>,
interpolated between the passes at which the products were taken. The predicted gap adds this optimism to the
in-sample losses of the same fit, so it uses no held-out date. The weight w is the clipping factor divided by the
number of rows in the batch. The first version ("mean") took one mean factor for all targets. "own" takes the
factor of the batch that held each target (clipping.py), because large gradients cause strong clipping.

    python gradient_report.py
"""

import design as D
import numpy as np
import pandas as pd
from report import TABLES

RATE, BATCH = 1e-5, 128
AT = np.array([0, 1, 2, 4, 8, 16])
PAPER = D.ROOT / "results/papers/icml_forecast_audit/replication/domains/tables/estimates.csv"


def predicted(dots, weight, kind):
    """Optimism at both origins after 1, 2, 4, 8 and 16 passes. dots: snapshots x targets x origins x kinds.
    weight: clipping factor over batch size, snapshots x targets."""
    c = (weight[:, :, None] * dots[:, :, :, kind]).mean(1)
    passes = np.arange(16)
    per = np.stack([np.interp(passes, AT, c[:, k]) for k in range(2)], 1)  # value at the start of each pass
    return RATE * np.cumsum(per, 0)[AT[1:] - 1]


def gap(inside, r):
    """Held-out minus in-sample benefit when the held-out losses are the in-sample ones plus r."""
    out = inside + r
    return 100 * (inside[:, 1] / inside[:, 0] - out[:, 1] / out[:, 0])


def bias(inside, r):
    """Difference in optimism over the held-out loss at the earlier origin, with the same estimate of that loss."""
    return 100 * (r[:, 0] - r[:, 1]) / (inside[:, 0] + r[:, 0])


def steps():
    """steps.py: effect of one update on its own target at the training origin, measured against first order."""
    rows = []
    for src in D.SOURCES:
        path = D.OUT / "gradients" / f"steps-{src}.npz"
        if not path.exists():
            continue
        with np.load(path) as f:
            seen, now, whole, after = f["seen"][:, :, 0], f["now"][:, 0], f["whole"][:, 0], f["after"]
        top = now.argmax()
        rows.append([src, len(now), 0, np.median(seen[:, 0] / now), now[top], seen[top, 0]])
        rows += [[src, len(now), k, np.median(seen[:, j] / whole), np.nan, np.nan] for j, k in enumerate(after) if k]
    d = pd.DataFrame(rows, columns=["src", "targets", "later_updates", "median_share", "largest_first_order", "largest_measured"])
    d.to_csv(TABLES / "gradient_steps.csv", index=False, float_format="%.4g")
    return d


def main():
    print(steps().to_string(index=False))
    est = pd.read_csv(PAPER)
    est = est[est.arm == "fixed"].astype({"stage": str}).set_index(["model", "source", "stage", "metric"]).value
    rows = []
    for path in sorted((D.OUT / "gradients").glob("*.npz")):
        if path.name.startswith(("clip-", "steps-", "size-")):
            continue
        model, src = path.stem.split("-")
        with np.load(path) as f:
            dots, clip, cr, train = f["dots"], f["clip"], f["cr"].astype(float), f["train"]
            assert f["drift"] < 0.02, (path, f["drift"])
        inside = cr[1:, train].mean(1)
        flat = np.repeat(clip[:, None] / BATCH, dots.shape[1], 1)
        versions = {"plain": (flat, 0), "mean": (flat, 1)}
        own = path.with_name(f"clip-{path.name}")
        if own.exists():
            with np.load(own) as f:
                versions["own"] = f["factor"], 1
        for name, (weight, kind) in versions.items():
            r = predicted(dots, weight, kind)
            g, b = gap(inside, r), bias(inside, r)
            for k, e in enumerate(AT[1:]):
                m = {q: est[model, src, str(e), q] for q in ("R_early", "R_mid", "gap_pp", "early_hold")}
                true = 100 * (m["R_early"] - m["R_mid"]) / m["early_hold"]
                rows.append([model, src, e, name, *r[k], g[k], b[k], m["R_early"], m["R_mid"], m["gap_pp"], true])
    d = pd.DataFrame(rows, columns=["model", "src", "passes", "kind", "R_early", "R_late", "gap", "bias", "measured_early", "measured_late",
                                   "measured_gap", "measured_bias"])
    d.to_csv(TABLES / "gradients.csv", index=False, float_format="%.6g")
    for kind, q in d.groupby("kind"):
        print(kind)
        for e, v in q.groupby("passes"):
            keep = v.R_late / v.R_early, v.measured_late / v.measured_early
            print(f"  passes {e:2d} cases {len(v)} rank correlation of biases {v.bias.corr(v.measured_bias, method='spearman'):.2f}",
                  f"median predicted {v.bias.median():.2f} measured {v.measured_bias.median():.2f}",
                  f"median ratio {np.median(v.bias / v.measured_bias):.2f}",
                  f"optimism at the training origin: rank correlation {v.R_early.corr(v.measured_early, method='spearman'):.2f} median ratio {np.median(v.R_early / v.measured_early):.2f}",
                  f"share kept, median {np.median(keep[0]):.2f} against {np.median(keep[1]):.2f}, correlation {np.corrcoef(*keep)[0, 1]:.2f}")


if __name__ == "__main__":
    main()
