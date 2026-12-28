"""Scores and paired intervals for new experiments. Only aggregate SENSE results persist."""

from pathlib import Path

import numpy as np
import pandas as pd
from combine_paths import assign, crps, exact

OUT = Path(__file__).parent


def summary(x, y, more=False):
    # B x n x T paths and B x T observations. All transforms relative to the same origin.
    def stats(x):
        d = np.diff(x, axis=-1)
        return np.stack([np.abs(d).max(-1), x.max(-1), x.mean(-1), np.abs(d).mean(-1)], -1)

    a = stats(x)
    b = stats(y)
    d = np.diff(x, axis=-1)
    dy = np.diff(y, axis=-1)
    out = dict(step=crps(x, y).mean(1), increment=crps(d, dy).mean(1))
    out.update(dict(zip(["ramp", "peak", "average", "variation"], crps(a, b).T)))
    if more:
        w = min(4, y.shape[1] // 2)

        def sustained(x):
            return (
                np.lib.stride_tricks.sliding_window_view(x, w, -1).mean(-1).max(-1, keepdims=True)
            )

        out["sustained"] = crps(sustained(x), sustained(y))[:, 0]
        # Variogram score at the adjacent lag, power 1/2.
        out["variogram"] = ((np.sqrt(np.abs(d)).mean(1) - np.sqrt(np.abs(dy))) ** 2).mean(-1)
    return out


def diagnostic(x, y):
    # Fraction of empirical CDF ranks in [0.1, 0.9], averaging over ties.
    # Sampling variability and discretisation affect this diagnostic.
    def points(x, y):
        low = (x < y[:, None]).mean(axis=1)
        high = (x <= y[:, None]).mean(axis=1)
        a = np.where(
            low == high,
            ((low >= 0.1) & (low <= 0.9)).astype(float),
            (np.minimum(high, 0.9) - np.maximum(low, 0.1)).clip(min=0)
            / np.maximum(high - low, 1e-10),
        )
        return 100 * a.mean(1)

    d = np.diff(x, axis=-1)
    dy = np.diff(y, axis=-1)
    r = np.abs(d).max(-1, keepdims=True)
    ry = np.abs(dy).max(-1, keepdims=True)
    return dict(
        step_coverage=points(x, y),
        increment_coverage=points(d, dy),
        ramp_coverage=points(r, ry),
        ramp_forecast=r.mean((1, 2)),
        ramp_observed=ry[:, 0],
        increment_width=d.std(1).mean(1),
        step_width=x.std(1).mean(1),
    )


def remove_factor(x, q):
    # Approximate single-factor update. Subtract the excess path-average
    # variance and reimpose provided quantiles. Exact only under stated assumptions.
    v = x - x.mean(1, keepdims=True)
    offset = v.mean(-1, keepdims=True)
    scale = offset.var(1, keepdims=True)
    delta = (v.var(1) - q.var(1)).mean(1)[:, None, None]
    gain = 1 - np.sqrt((1 - delta / np.maximum(scale, 1.0e-12)).clip(0, 1))
    return assign(x - offset * gain, q)


def algorithms(x, q, extended=True):
    out = {"rank": assign(x, q), "penalty": exact(x, q, 4.0), "level": remove_factor(x, q)}
    if extended:
        b = x - x.mean(1, keepdims=True)
        scaled = b * q.std(1, keepdims=True) / b.std(1, keepdims=True).clip(min=1e-10)
        out["scaled"] = exact(scaled, q, 4.0)
        out["penalty16"] = exact(x, q, 16.0)
        out["equal"] = q
    for v in out.values():
        np.testing.assert_array_equal(np.sort(v, axis=1), q)
    return out


def report(units, refs, label, details=True):
    # Equal weight per task or site, paired multiplier intervals.
    data = []
    results = []
    diag = []
    rng = np.random.default_rng(71921)
    groups = pd.factorize(np.array([g["family"] for g in units]))[0]
    boot = rng.exponential(size=(2999, groups.max() + 1))[:, groups]
    boot /= boot.sum(1, keepdims=True)
    dated = "dates" in units[0]
    if dated:
        time = rng.exponential(size=(len(boot), max(np.max(g["dates"] // 14) for g in units) + 1))
    methods = list(units[0]["metrics"])
    count = sum(g["n"] for g in units)
    for g in units:
        assert methods == list(g["metrics"])
        if not dated:
            data.extend(
                [
                    dict(
                        task=g["name"],
                        family=g["family"],
                        cases=g["n"],
                        method=k,
                        **{t: v.mean() for t, v in scores.items()},
                    )
                    for k, scores in g["metrics"].items()
                ]
            )
    names = list(units[0]["metrics"][methods[0]])
    for metric in names:
        a = [np.stack([g["metrics"][k][metric] for k in methods], 1) for g in units]
        raw = np.stack([m.mean(0) for m in a])
        assert np.isfinite(raw).all() and (raw >= -1.0e-9).all()
        scores = np.log(raw.clip(min=1.0e-12))
        if dated:
            vals = np.zeros((len(boot), len(methods)))
            for j, (g, m) in enumerate(zip(units, a)):
                wg = time[:, g["dates"] // 14]
                vals += (
                    np.log(((wg @ m) / wg.sum(1, keepdims=True)).clip(min=1.0e-12))
                    * boot[:, j, None]
                )
        else:
            vals = boot @ scores
        for ref in refs:
            k = methods.index(ref)
            lower, upper = np.percentile(
                100 * (1 - np.exp(vals - vals[:, k, None])), [2.5, 97.5], axis=0
            )
            gain = 100 * (1 - np.exp((scores - scores[:, k, None]).mean(0)))
            for i, method in enumerate(methods):
                results.append(
                    dict(
                        experiment=label,
                        metric=metric,
                        method=method,
                        ref=ref,
                        gain=gain[i],
                        low=lower[i],
                        high=upper[i],
                        wins=(scores[:, i] < scores[:, k] - 1e-10).sum(),
                        units=len(raw),
                        groups=groups.max() + 1,
                        cases=count,
                        zero_groups=(raw[:, i] <= 1e-12).sum(),
                    )
                )
    if details:
        for key in methods:
            a = {
                k: np.array([g["diag"][key][k].mean() for g in units])
                for k in units[0]["diag"][key]
            }
            forecast = a.pop("ramp_forecast")
            obs = a.pop("ramp_observed")
            row = {k: v.mean() for k, v in a.items()}
            row["ramp_bias_pct"] = 100 * (
                np.exp(np.log(forecast.clip(min=1.0e-10) / obs.clip(min=1.0e-10)).mean()) - 1
            )
            diag.append(dict(experiment=label, method=key, **row))
        pd.DataFrame(diag).to_csv(
            OUT / (label + "_diagnostics.csv"), index=False, float_format="%.7f"
        )
    if not dated:
        pd.DataFrame(data).to_csv(OUT / (label + "_raw.csv"), index=False, float_format="%.10g")
    df = pd.DataFrame(results)
    df.to_csv(OUT / (label + "_scores.csv"), index=False, float_format="%.7f")
    print(
        label,
        count,
        df[(df.ref == refs[0]) & (df.metric.isin(["ramp", "step", "increment", "peak"]))]
        .pivot(index="method", columns="metric", values="gain")
        .round(2)
        .to_string(),
        flush=True,
    )
    return df
