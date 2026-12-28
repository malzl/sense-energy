"""Recalibration of the scalar ensemble functional distributions by exact CRPS.
These baselines do not need to preserve the original half-hour distributions.
"""

import numpy as np
import torch
from sklearn.isotonic import IsotonicRegression
from torch import nn


def terms(ordered, y):
    # On a gap [x_j,x_{j+1}], the observed CDF is 1 over the upper
    # max(x_{j+1}-max(x_j,y),0) portion. Tied observations have zero gap.
    gap = np.diff(ordered, axis=2)
    assert gap.min() >= 0.0
    above = np.maximum(0.0, ordered[:, :, 1:] - np.maximum(ordered[:, :, :-1], y[:, :, None]))
    tail = np.maximum(0.0, ordered[:, :, 0] - y) + np.maximum(0.0, y - ordered[:, :, -1])
    return gap, above, tail


def evaluate(terms, cdf):
    gap, above, tail = terms
    loss = tail + (gap * cdf**2 + above * (1.0 - 2.0 * cdf)).sum(2)
    assert np.min(loss) > -1.0e-10
    return loss


def isotonic(terms, mass):
    gap, above, _ = terms
    den = np.einsum("i,ihp->hp", mass, gap)
    num = np.einsum("i,ihp->hp", mass, above)
    idx = np.arange(den.shape[-1])
    out = []
    for n, d in zip(num, den, strict=True):
        # Observational ties may leave an unidentified CDF value at some ranks.
        # An infinitesimal prior puts it at the nearest feasible uniform CDF value.
        eps = 1.0e-12
        val = (n + eps * (idx + 1.0) / (len(idx) + 1.0)) / (d + eps)
        out.append(
            IsotonicRegression(y_min=0.0, y_max=1.0).fit_transform(idx, val, sample_weight=d + eps)
        )
    return np.array(out)


def model(x, xt, a, t, scales, mass, seed, kind):
    # Same covariates, hidden layer, AdamW settings, steps and dropout as the copula model.
    torch.manual_seed(seed)
    norm = x.std(0).clip(0.01)
    mu = x.mean(0)

    def normed(z):
        return torch.tensor(((z - mu) / norm).clip(-5.0, 5.0), dtype=torch.float32)

    xx = normed(x)
    n, h, p = a.shape
    out = p if kind == "ranks" else 2
    net = nn.Sequential(
        nn.Linear(x.shape[1], 24), nn.Tanh(), nn.Dropout(0.2), nn.Linear(24, h * out)
    )
    opt = torch.optim.AdamW(net.parameters(), lr=0.025, weight_decay=0.03)
    w = mass[:, None, None] / scales[None, :, None] / h
    if kind == "ranks":
        g, u, _ = terms(a, t)
        s = torch.tensor(g * w, dtype=torch.float32)
        d = torch.tensor(2 * u * w, dtype=torch.float32)
    else:
        z = torch.tensor(a, dtype=torch.float32)
        obs = torch.tensor(t, dtype=torch.float32)
        std = z.std(dim=2, correction=0).maximum(0.05 * z.mean(2)).clamp_min(0.01)
        center = z.mean(2)
        q = torch.tensor((2 * np.arange(p) + 1 - p) / (p * p), dtype=torch.float32)
        weights = torch.tensor(w[:, :, 0], dtype=torch.float32)
    for _ in range(100):
        v = net(xx).reshape(n, h, out)
        if kind == "ranks":
            cum = v.softmax(-1).cumsum(-1)[:, :, :-1]
            loss = (cum * (s * cum - d)).sum()
        else:
            shift = std * 2 * v[:, :, 0].tanh()
            scale = (v[:, :, 1].tanh() * 1.5).exp()
            f = (
                center[:, :, None]
                + shift[:, :, None]
                + scale[:, :, None] * (z - center[:, :, None])
            ).clamp_min(0)
            loss = (weights * ((f - obs[:, :, None]).abs().mean(2) - f @ q)).sum()
        opt.zero_grad()
        loss.backward()
        opt.step()
    net.eval()
    with torch.inference_mode():
        pred = net(normed(xt)).reshape(len(xt), h, out).double()
        if kind == "ranks":
            return pred.softmax(-1).cumsum(-1)[:, :, :-1].numpy()
        return pred.tanh().numpy()


def benchmark(x, xt, a, t, b, y, scales, m, crps):
    scores = {}
    test = terms(b, y)
    p = a.shape[-1]
    np.testing.assert_allclose(
        evaluate(test, np.arange(1, p) / p), crps(b, y), atol=1.0e-10, rtol=0.0
    )
    scores["rank_cal"] = evaluate(test, isotonic(terms(a, t), m))
    seeds = (413, 103, 1709)
    for kind in ("ranks", "affine"):
        pred = np.mean([model(x, xt, a, t, scales, m, seed, kind) for seed in seeds], axis=0)
        if kind == "ranks":
            scores["rank_net"] = evaluate(test, pred)
        else:
            center = b.mean(-1)
            spread = np.maximum(b.std(-1), np.maximum(0.05 * center, 0.01))
            shift = spread * 2 * pred[:, :, 0]
            slope = np.exp(pred[:, :, 1] * 1.5)
            res = np.maximum(
                0.0,
                center[:, :, None]
                + shift[:, :, None]
                + slope[:, :, None] * (b - center[:, :, None]),
            )
            scores["affine_net"] = crps(res, y)
    return scores
