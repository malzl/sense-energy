"""Select a confidence-gated external donor correction with issue-time predictors only."""

import json
import sys

import numpy as np
import pandas as pd
import torch
from attention_cases import OUT, QS
from attention_forecast import load, predict, score, summary
from scipy.optimize import minimize
from scipy.special import expit


@torch.inference_mode()
def run(m):
    model = load(m)
    df = pd.read_parquet(OUT / "cases.parquet")
    with np.load(OUT / "cases.npz") as f:
        x, y, good, gaps = [f[k] for k in ("x", "y", "good", "gap")]
    ids = np.arange(len(x))
    scale = df.scale.to_numpy()
    train, dev, test = [np.flatnonzero(df.split.eq(s)) for s in ("train", "dev", "test")]
    gap = int(gaps.min())
    assert gap == gaps.max()
    q = np.concatenate(
        [
            predict(model, m, x[part], gap + 48)[:, gap:]
            for part in np.array_split(ids, int(np.ceil(len(ids) / 32)))
        ]
    )
    donor = x[ids[:, None], good[:, None] + np.arange(48)]
    prefix = x[ids[:, None], good[:, None] - gap - 48 + np.arange(48)]
    recent = x[:, -48:]
    # Training determines all feature centering, scaling and fitted coefficients.
    feat = np.column_stack(
        [
            abs(prefix - recent).mean(axis=1) / scale,
            abs(q[:, :, 4] - donor).mean(axis=1) / scale,
            (recent.mean(axis=1) - prefix.mean(axis=1)) / scale,
            (q[:, :, -1] - q[:, :, 0]).mean(axis=1) / scale,
        ]
    )
    feat = np.clip(
        (feat - feat[train].mean(axis=0)) / np.maximum(feat[train].std(axis=0), 1.0e-6), -6, 6
    )
    feat = np.column_stack([np.ones(len(x)), feat])

    def fit(offset):
        d = donor + offset[:, None] - q[:, :, 4]

        def loss(w):
            weight = expit(feat[train] @ w)
            pred = q[train] + weight[:, None, None] * d[train, :, None]
            e = score(pred, y[train], scale[train]).mean() + 0.0002 * w[1:] @ w[1:]
            residual = y[train, :, None] - pred
            deriv = np.where(residual >= 0, -QS, 1 - QS)
            grad = (
                (
                    ((deriv * d[train, :, None]).mean(axis=(1, 2)) / scale[train])
                    * weight
                    * (1 - weight)
                )
                @ feat[train]
                / len(train)
            )
            grad[1:] += 0.0004 * w[1:]
            return e, grad

        res = minimize(
            loss,
            np.array([-2.0, 0, 0, 0, 0]),
            jac=True,
            method="L-BFGS-B",
            bounds=[(-12, 6)] + [(-6, 6)] * 4,
        )
        if not res.success:
            raise ValueError(res.message)
        w = expit(feat @ res.x)
        return q + w[:, None, None] * d[:, :, None], res.x, w

    sel = json.loads((OUT / f"{m}_selection.json").read_text())
    scalar = q + sel["weight"] * (donor - q[:, :, 4])[:, :, None]
    trials = {"selected_scalar": scalar}
    coefs = {}
    for name, off in (
        ("gated_donor", np.zeros(len(x))),
        ("gated_level_matched_donor", (recent - prefix).mean(axis=1)),
    ):
        preds, w, weights = fit(off)
        trials[name] = preds
        coefs[name] = dict(coefficients=w.tolist(), mean_test_weight=float(weights[test].mean()))
    dev_loss = {
        arm: float(summary(score(pred[dev], y[dev], scale[dev]), df.iloc[dev]))
        for arm, pred in trials.items()
    }
    best = min(dev_loss, key=dev_loss.get)
    rows = []
    for arm, pred in {**trials, "strong_external": trials[best]}.items():
        z = df.iloc[test].copy()
        z["arm"] = arm
        z["pinball_pct"] = 100 * score(pred[test], y[test], scale[test])
        z["mae_pct"] = 100 * abs(pred[test, :, 4] - y[test]).mean(axis=1) / scale[test]
        rows.append(z)
    pd.concat(rows, ignore_index=True).to_parquet(OUT / f"{m}_external_scores.parquet", index=False)
    (OUT / f"{m}_external_selection.json").write_text(
        json.dumps(dict(selected=best, development=dev_loss, fits=coefs), indent=2) + "\n"
    )


if __name__ == "__main__":
    run(sys.argv[1])
