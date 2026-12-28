"""Fit CRPS mixtures on public tasks only, evaluate on matched SENSE cases."""

import numpy as np
import pandas as pd
import torch
from combination import fit, pieces
from combine_paths import HERE, affine, assign, exact, primary, report, smooth
from experiments import crps, weights
from nonlinear_ref import project
from path_model import features
from streams import LEVELS, arrange, hospital, public, quantiles


def prep(g):
    ix = g["subset"]
    n = g["path"].shape[1]
    obs = g["y"][ix]
    m = obs.shape[-1]
    x = g["path"]
    q = g["q"][ix]
    M = g["M"]
    r = len(M)
    z = arrange(q, g["pit"][ix], n)
    v = quantiles(q, n)
    low = int(np.argmin(np.abs(LEVELS - 0.05)))
    high = int(np.argmin(np.abs(LEVELS - 0.95)))
    clipped = np.clip(v, q[..., low][:, None], q[..., high][:, None])
    gap = features(torch.tensor(z, dtype=torch.float64), torch.tensor(M, dtype=torch.float64))[3][
        :, :, :, 1
    ].numpy()
    paths = {
        "PathFM": x,
        "Historical": z[:, :, :m],
        "Ridge": z[:, :, :m] + gap,
        "Projection": project(z, M),
        "Historical affine": affine(z, m, r),
        "Ranks": assign(x, v[:, :, :m]),
        "Capped ranks": assign(x, clipped[:, :, :m]),
        "Assignment": exact(x, v[:, :, :m]),
        "Capped assignment": exact(x, clipped[:, :, :m]),
        "Smooth": smooth(x, v, M, 4.0),
        "Capped smooth": smooth(x, clipped, M, 4.0),
    }
    if g["source"] == "SENSE":
        paths = {k: a.clip(min=0) for k, a in paths.items()}
    xy = {k: primary(a) for k, a in paths.items()}
    xy["Direct"] = np.concatenate(
        [v[:, :, :m], v[:, :, m : m + 1] / m, v[:, :, m + r : m + r + 1]], axis=-1
    )

    def ramp(a):
        return np.abs(np.diff(a, axis=-1)).max(-1, keepdims=True)

    coeff = {}
    for target in ["ramp", "peak", "combined"]:
        if target == "ramp":
            d = {k: ramp(a) for k, a in paths.items()}
            truth = ramp(obs)
        elif target == "peak":
            d = {k: a[:, :, -1:] for k, a in xy.items()}
            truth = obs.max(-1, keepdims=True)
        else:
            d = xy
            truth = primary(obs)
        w = weights(m) if target == "combined" else np.ones(1)
        L, Q = pieces(np.stack(list(d.values()), axis=1), truth, w)
        diag = L + np.diagonal(Q, axis1=-2, axis2=-1)
        np.testing.assert_allclose(
            diag, np.column_stack([crps(a, truth) @ w for a in d.values()]), atol=1.0e-7
        )
        coeff[target] = list(d), L, Q
    return dict(
        name=g["name"],
        source=g["source"] + "_pool",
        group=g["group"],
        dates=g["dates"][ix],
        metrics={},
        draws=n,
        coeff=coeff,
    )


def score(data, public_data):
    weights_table = []
    for g in data:
        other = [d for d in public_data if d["group"] != g["group"] or g["source"] == "SENSE_pool"]
        for target, (names, L, Q) in g["coeff"].items():
            coeff = []
            for d in other:
                keys, l, q = d["coeff"][target]
                assert keys == names
                den = (l[:, 0] + q[:, 0, 0]).mean()
                coeff.append((l.mean(0) / den, q.mean(0) / den))
            ref = fit(
                np.mean([c[0] for c in coeff], axis=0), np.mean([c[1] for c in coeff], axis=0)
            )
            hindsight = fit(L.mean(0), Q.mean(0))

            def evaluate(w):
                return L @ w + np.einsum("bij,i,j->b", Q, w, w)

            raw = L + np.diagonal(Q, axis1=-2, axis2=-1)
            assert evaluate(hindsight).mean() <= raw.mean(0).min() + 1e-7
            for i, k in enumerate(names):
                g["metrics"].setdefault(k, {})[target] = raw[:, i]
                if g is data[0] and g["source"] == "SENSE_pool":
                    weights_table.append(dict(metric=target, method=k, weight=ref[i]))
            for k, w in [
                ("Public fit", ref),
                ("Hindsight", hindsight),
                ("Uniform", np.ones_like(ref) / len(ref)),
            ]:
                g["metrics"].setdefault(k, {})[target] = evaluate(w)
    if weights_table:
        pd.DataFrame(weights_table).to_csv(
            HERE / "public_weights.csv", index=False, float_format="%.8f"
        )
    report(data)


if __name__ == "__main__":
    torch.set_num_threads(1)
    a = [prep(g) for g in public()]
    score(a, a)
    score([prep(g) for g in hospital()], a)
