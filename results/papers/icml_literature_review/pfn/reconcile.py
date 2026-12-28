"""Linear coherent reconciliations. One total and its components.
In signed coordinates S=(1,-1,...,-1) the sum of errors is the forecast discrepancy.
"""

import numpy as np
import torch
from prior import HERE, Model
from probabilistic import Forecast


def models(prob=False):
    members = []
    for seed in [17, 23, 41]:
        m = Forecast() if prob else Model()
        tag = "crps" if prob else "prior"
        m.load_state_dict(
            torch.load(HERE / f"{tag}_{seed}.pt", map_location="cpu", weights_only=True)
        )
        members.append(m.eval())
    return members


def divide(x, y, default=0.0):
    return np.divide(
        x,
        y,
        out=np.broadcast_to(default, np.broadcast_shapes(x.shape, y.shape)).astype(float).copy(),
        where=np.abs(y) > 1.0e-20,
    )


def shrink(u):
    """MinT with the off-diagonal correlations shrunk toward zero.
    Estimate the variance of each sample correlation from standardised products.
    """
    b, n, p = u.shape
    x = u - u.mean(1, keepdims=True)
    var = (x * x).mean(1)
    w = divide(x, np.sqrt(var[:, None, :]))
    r = w.transpose(0, 2, 1) @ w / n
    w2 = w * w
    vv = (w2.transpose(0, 2, 1) @ w2 / n - r**2) / (n - 1)

    def off(m):
        return (m.sum((1, 2)) - m.trace(axis1=1, axis2=2))[:, None]

    mix = divide(off(vv), off(r * r), 1.0).clip(0, 1)
    raw = (x * x.sum(-1, keepdims=True)).mean(1)
    v = (1 - mix) * raw + mix * var
    return divide(v, v.sum(-1, keepdims=True), 1 / p)


def simple(u):
    b, n, p = u.shape
    bu = np.zeros((b, p))
    bu[:, 0] = 1.0
    ols = np.full_like(bu, 1 / p)
    var = (u * u).mean(1)
    s = var.sum(-1, keepdims=True)
    diag = divide(var, s, 1 / p)
    d = u.sum(-1, keepdims=True)
    dd = (d * d).mean(1)
    raw = divide((u * d).mean(1), dd, 1 / p)
    raw = np.where(dd > 1e-10 * s, raw, diag)
    out = {
        "Bottom up": bu,
        "OLS": ols,
        "Variance": diag,
        "MinT shrink": shrink(u),
        "Moment": raw,
        "Half bottom up": (raw + bu) * 0.5,
    }
    # Estimate slope noise in dependent errors as though the origins were independent.
    # This heuristic shrinks noisy regression coefficients toward a common coherent rule.
    noise = ((u - d * raw[:, None, :]) ** 2).mean(1) / (n - 1)
    for name, target in [("Bottom up shrink", bu), ("Variance shrink", diag)]:
        signal = (raw - target) ** 2 * dd
        amount = divide(
            divide(noise, var).sum(1, keepdims=True), divide(signal, var).sum(1, keepdims=True), 1.0
        ).clip(0, 1)
        out[name] = (1 - amount) * raw + amount * target
    return out


@torch.inference_mode()
def neural(u, nets):
    x = torch.from_numpy(u).float()
    estimates = np.stack([m(x).double().numpy() for m in nets])
    # Round-off correction in the total.
    estimates[:, :, 0] += 1.0 - estimates.sum(-1)
    return estimates


def crps(error, draws):
    """Empirical CRPS at each node. Error is forecast minus observation.
    Forecast draws are symmetric about the reconciled point forecast.
    """
    x = np.concatenate([draws, -draws], axis=1)
    k = x.shape[1]
    weight = (2 * np.arange(k) + 1 - k) / k**2
    return np.abs(x - error[:, None, :]).mean(1) - (np.sort(x, axis=1) * weight[None, :, None]).sum(
        1
    )


@torch.inference_mode()
def probabilistic(u, d, nets):
    x, t = torch.from_numpy(u).float(), torch.from_numpy(d).float()
    a = np.stack([m(x, t).double().numpy() for m in nets])
    return a / a.sum(-1, keepdims=True)


def evaluate(f, y, s, n, nets, prob_nets):
    assert f.shape == y.shape and np.isfinite(f).all() and np.isfinite(y).all()
    np.testing.assert_allclose(y[:, :, 0], y[:, :, 1:].sum(-1), rtol=1.0e-6, atol=1.0e-7)
    b, _, p = f.shape
    # Common scale for all nodes in the group. No node-specific reweighting in the projection.
    den = s[:, :1]
    assert (den > 0).all()
    signed = np.r_[1.0, -np.ones(p - 1)]
    history = (f[:, -n - 1 : -1] - y[:, -n - 1 : -1]) * signed / den[:, None, :]
    test = f[:, -1] * signed / den
    observed = y[:, -1] * signed / den
    discrepancy = test.sum(-1, keepdims=True)
    past = history.sum(-1, keepdims=True)
    w = simple(history)
    members = neural(history, nets)
    w["Prior"] = members.mean(0)
    probs = probabilistic(history, discrepancy, prob_nets)
    w["CRPS model"] = probs.mean(0)
    for i, net in enumerate(probs):
        w["Seed CRPS " + str(i + 1)] = net
    for i, net in enumerate(members):
        w["Seed " + str(i + 1)] = net
    # TD reroutes the forecast of the total to mean historical shares.
    mass = np.abs(y[:, -n - 1 : -1, 1:]).sum(1)
    split = divide(mass, mass.sum(1, keepdims=True), 1 / (p - 1))
    top = np.c_[np.ones(b), -split]
    # Additional comparisons. Route all or half of the difference to components
    # using the relative magnitude of their forecasts at the current origin.
    now = np.abs(test[:, 1:])
    w["Forecast shares"] = np.c_[np.zeros(b), divide(now, now.sum(1, keepdims=True), 1 / (p - 1))]
    w["Half shares"] = 0.5 * (w["Bottom up"] + w["Forecast shares"])
    # Same non-negativity restriction for the prior and the classical estimates.
    for k in ["Prior", "Moment", "MinT shrink", "Variance shrink", "Bottom up shrink"]:
        positive = w[k].clip(min=0.0)
        w[k + " bounded"] = positive / positive.sum(1, keepdims=True)
    # Common symmetric residuals keep predictive spread fixed in a sensitivity analysis.
    reference = history - past * w["Bottom up"][:, None, :]
    for name, a in list(w.items()) + [("Top down", None), ("Unreconciled", None)]:
        if name == "Top down":
            pred = test[:, :1] * top
            draws = history[:, :, :1] * top[:, None, :]
        elif name == "Unreconciled":
            pred = test
            draws = history
        else:
            np.testing.assert_allclose(a.sum(1), 1.0, atol=1.0e-6)
            pred = test - discrepancy * a
            draws = history - past * a[:, None, :]
        if name != "Unreconciled":
            assert np.max(np.abs(pred.sum(-1))) < 1.0e-6 * max(1.0, np.max(np.abs(test)))
            assert np.max(np.abs(draws.sum(-1))) < 1.0e-6 * max(1.0, np.max(np.abs(history)))
        error = pred - observed
        score = crps(error, draws)
        same = crps(error, reference)

        def levels(v):
            return np.c_[v[:, 0], v[:, 1:].sum(1)]

        # Divide both levels by the same pre-period magnitude of the total.
        # Summed component scores avoid dividing by the size of tiny components.
        yield (
            name,
            dict(
                crps=levels(score), fixed=levels(same), mae=levels(abs(error)), mse=levels(error**2)
            ),
        )
