"""Which information in a forecast distribution helps beyond its median?

Measure nine quantile losses. Fit nonnegative mixtures of centred quantiles
on previous forecasts only, holding the median and labels fixed in each test.
Inputs stay local. Run from repository root.
"""

import sys

import numpy as np
from duration_data import PUBLIC, ROOT, TEMP, tasks, weekly
from public_inputs import LEVELS
from scipy.optimize import minimize
from scipy.special import ndtri

TAU = np.arange(1, 10) / 10
GAUSS = ndtri(TAU)
GAUSS /= np.mean(abs(GAUSS))


def deciles(x):
    return np.quantile(x, TAU, axis=1).transpose(1, 2, 0)


def empirical(errors):
    result = np.quantile(errors, TAU, axis=0).T
    # Optimal order-constrained fit subject to keeping the existing median.
    result[:, :4] = np.minimum(result[:, :4], 0)
    result[:, 4] = 0
    result[:, 5:] = np.maximum(result[:, 5:], 0)
    return result


def terms(q, y):
    med = q[:, :, 4]
    z = q - med[:, :, None]
    width = np.mean(abs(z), axis=(1, 2))
    shape = np.divide(
        z,
        width[:, None, None],
        out=np.broadcast_to(GAUSS, z.shape).copy(),
        where=width[:, None, None] > 0,
    )
    assert np.allclose(z, shape * width[:, None, None])
    return width, shape, y - med


def templates(q, y, idx):
    scale, pattern, e = terms(q, y)

    def average(i):
        return scale[i].mean(), pattern[i].mean(0), empirical(e[i])

    pool = average(slice(None))
    out = {None: pool}
    for key in np.unique(idx):
        take = idx == key
        if take.all():
            out[key] = pool
        else:
            local = average(take)
            weight = take.sum() / (take.sum() + 8)
            out[key] = tuple(
                weight * v + (1 - weight) * p for v, p in zip(local, pool, strict=True)
            )
    return out


def design(q, y, idx, ref):
    scale, pattern, e = terms(q, y)
    u, b, past = map(np.stack, zip(*(ref.get(j, ref[None]) for j in idx), strict=True))
    base = u[:, None, None] * b
    actual = q - q[:, :, 4:5]
    level = scale[:, None, None] * b
    profile = u[:, None, None] * pattern
    return e, dict(
        base=base,
        level=level,
        profile=profile,
        raw=actual,
        past=past,
        fixed=np.ones_like(q) * GAUSS,
        vary=abs(actual).mean(2, keepdims=True) * GAUSS,
    )


def pinball(r):
    return 2 * np.maximum(TAU * r, (TAU - 1) * r)


def fit(e, d, keys):
    # Convex objective. Common positive rescaling makes small and large panels
    # use comparable optimisation tolerances.
    denom = max(np.mean(abs(e)), np.mean(abs(d["raw"])), 1.0e-10)
    norm = np.maximum([np.mean(abs(d[k])) for k in keys], 1.0e-10)
    columns = np.stack([d[k].ravel() / s for k, s in zip(keys, norm, strict=True)])
    target = (e / denom).ravel()

    def objective(w):
        gap = target[:, None] - (w @ columns).reshape(-1, len(TAU))
        loss = pinball(gap).mean()
        gradient = columns @ (2 * ((gap < 0) - TAU)).ravel() / gap.size
        return loss, gradient

    opt = minimize(
        objective,
        np.ones(len(keys)) / len(keys),
        jac=True,
        method="L-BFGS-B",
        bounds=[(0, None)] * len(keys),
        options={"maxiter": 120, "maxls": 60, "ftol": 1e-10, "gtol": 1e-7},
    )
    assert np.isfinite(opt.fun) and opt.success, opt.message
    return dict(zip(keys, opt.x * denom / norm, strict=True))


FITS = {
    "scaled": ["raw"],
    "usual": ["base"],
    "size": ["level"],
    "relative": ["profile"],
    "both": ["base", "raw"],
    "parts": ["base", "level", "profile", "raw"],
    "normal": ["fixed", "vary"],
    "resmix": ["past", "raw"],
    "all": ["base", "level", "profile", "raw", "past"],
}


def training(q, y, idx):
    refs = templates(q, y, idx)
    e, designs = design(q, y, idx, refs)
    weights = {label: fit(e, designs, keys) for label, keys in FITS.items()}
    weights["raw"] = {"raw": 1.0}
    weights["past"] = {"past": 1.0}
    weights["simple"] = {"past": 0.5, "raw": 0.5}
    return refs, weights


def testing(q, y, idx, params):
    ref, weights = params
    e, designs = design(q, y, idx, ref)
    scores = {}
    for label, w in weights.items():
        pred = sum(v * designs[k] for k, v in w.items())
        assert np.min(np.diff(pred, axis=-1)) >= -1.0e-8 and np.max(np.abs(pred[:, :, 4])) < 1.0e-8
        scores[label] = pinball(e[:, :, None] - pred).mean((1, 2))
    return scores


def report(domain, model, name, scores, blocks=None):
    rows = np.column_stack(list(scores.values()))
    gain = 100 * (1 - rows.mean(0) / scores["raw"].mean())
    print(
        domain,
        model,
        name,
        len(rows),
        f"{scores['raw'].mean():.7f}",
        *map(lambda a: f"{a:.4f}", gain),
        flush=True,
    )
    if blocks is not None:
        _, idx = np.unique(blocks, return_inverse=True)
        loss = np.stack([np.bincount(idx, weights=k) for k in scores.values()], axis=1)
        w = np.random.default_rng(42).exponential(size=(1999, len(loss)))
        s = w @ loss
        for baseline in ["raw", "scaled", "both", "resmix", "normal", "past"]:
            i = list(scores).index(baseline)
            j = list(scores).index("all")
            lo, hi = np.quantile(100 * (1 - s[:, j] / s[:, i]), [0.025, 0.975])
            print(
                "#",
                model,
                name,
                "all vs",
                baseline,
                round(100 * (1 - scores["all"].mean() / scores[baseline].mean()), 4),
                np.round([lo, hi], 4),
            )


def electricity():
    for name in (*PUBLIC, "sites"):
        for model in ["PathFM", "Chronos2-history"]:
            x, y, unit, _ = weekly(name, "train", model)
            fit_params = training(deciles(x), y, unit)
            del x
            x, y, unit, blocks = weekly(name, "test", model)
            scores = testing(deciles(x), y, unit, fit_params)
            report("SENSE" if name == "sites" else "Power", model, name, scores, blocks)
            del x


def temperature():
    from weather_paths import panels

    for name, x, y, unit, issue in panels():
        # Station and initialisation cycle are always known.
        idx = unit * 24 + issue.astype("datetime64[h]").astype(int) % 24
        q = deciles(x)
        if name == "IFS-fit":
            fit_params = training(q, y, idx)
        else:
            week = ((issue - issue.min()).astype("timedelta64[D]").astype(int)) // 7
            report("Weather", name, "air", testing(q, y, idx, fit_params), week)


def fev():
    from fev_split import splits

    masks = splits()
    indices = np.argmin(abs(np.array(LEVELS)[None, :] - TAU[:, None]), axis=1)
    np.testing.assert_allclose(np.array(LEVELS)[indices], TAU)
    for name, _family, sel, _ctx, y, _ in tasks():
        if name not in masks:
            continue
        train, test = masks[name]
        with np.load(ROOT / f"experiments/icml_scout/public/data/{name}.npz") as f:
            scale = f["se"][sel]
        valid = np.isfinite(scale) & (scale > 0)
        train, test = train & valid, test & valid
        scale = np.where(valid, scale, 1.0)
        assert not np.any(train & test) and train.any() and test.any()
        for model, kind in [("PathFM", "paths"), ("Chronos3", "margins")]:
            with np.load(TEMP / f"{kind}_{name}.npz") as f:
                np.testing.assert_array_equal(f["sel"], sel)
                x = f["forecast"].astype(float)
            q = deciles(x) if kind == "paths" else np.sort(x[:, 0], axis=-1)[:, :, indices]
            q = q / scale[:, None, None]
            norm = y / scale[:, None]
            params = training(q[train], norm[train], np.zeros(train.sum(), int))
            report(
                "FEV", model, name, testing(q[test], norm[test], np.zeros(test.sum(), int), params)
            )


if __name__ == "__main__":
    print("domain model task n score", *FITS, "raw past simple", flush=True)
    if "--weather" in sys.argv:
        temperature()
    elif "--fev" in sys.argv:
        fev()
    else:
        electricity()
