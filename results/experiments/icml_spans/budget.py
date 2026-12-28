"""Re-use frozen forecasts to choose duration, power, start and whether to act.

All values and costs are percentage points of historical mean demand. The
scheduled amount is fixed. Clipping at zero can reduce actual energy removed.
Only aggregates are written. Run from the repository root, see REPRODUCTION.md.
"""

import argparse
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

# Resolution must be set before importing the training code.
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("domain", nargs="+")
    parser.add_argument("--paths", type=Path, help="directory of saved PathFM batches")
    args = parser.parse_args()
    if len(args.domain) > 1:
        for name in args.domain:
            option = ["--paths", str(args.paths)] if args.paths else []
            subprocess.run([sys.executable, "-Bu", __file__, name, *option], check=True)
        sys.exit()
    domain = args.domain[0]
    directory = Path(__file__).resolve().parent / "local" / domain / "test"
    os.environ["SPANS_SLOTS"] = str(np.load(directory / "y.npy", mmap_mode="r").shape[1])

import torch
from data import LOCAL, OUT, load
from fit import predict
from peak_spans import B, H, T, gap, recover
from score import SEEDS
from timing_policy import hits

WIDTH = (T // 12, T // 6)
POWER = (20, 10)
LIMIT = 20.0
TOL = 1e-10  # units of percentage points of the mean
assert WIDTH[0] * POWER[0] == WIDTH[1] * POWER[1]


def reductions(y):
    """Cases by starts. With paths, average across scenarios before selection."""
    values = []
    for k, d in zip(WIDTH, POWER, strict=True):
        a = np.minimum(100.0 * gap(y, k), d)
        values.append(a.mean(1) if y.ndim == 3 else a)
    return values


def model_values(domain, kind, seed, x):
    p = predict(domain, kind, seed, 100, x)
    values = []
    for k, d in zip(WIDTH, POWER, strict=True):
        band = d // 5 - 1
        if kind in ("value", "survival"):
            raw = p.reshape(-1, B, H, T)[:, :, k - 1, : T - k + 1]
            if kind == "survival":
                raw = np.sort(raw, axis=1)[:, ::-1]
                frac = raw[:, : band + 1].astype(float).mean(1)
            else:
                frac = raw[:, band].astype(float)
        else:
            frac = recover(p, k)[:, band]
        assert frac.min() >= -1e-6 and frac.max() < 1.00001
        values.append(d * np.clip(frac, 0, 1))
    return values


def mixture(a, b):
    return [(v + u) / 2 for v, u in zip(a, b, strict=True)]


def separate_fees(v, r, other):
    """Expected net reward from selecting this duration with two iid uniform costs.

    At own surplus z in (0,v), the probability of beating the other option
    is 1 - max(other-z,0)/LIMIT. Integrate (r-v+z) times this probability.
    """
    t = np.minimum(v, other)
    overlap = (r - v) * (other * t - t**2 / 2) + other * t**2 / 2 - t**3 / 3
    return (v * r - v**2 / 2) / LIMIT - overlap / LIMIT**2


def best(value, truth):
    v = value.max(1)
    ok = value >= v[:, None] - TOL
    return v, (ok * truth).sum(1) / ok.sum(1)


def evaluate(pred, truth):
    """Uniform over tied active pairs. Abstention wins at the cost boundary."""
    (a, x), (b, y) = (best(p, r) for p, r in zip(pred, truth, strict=True))
    v = np.maximum(a, b)
    # Count ties over all starts of both durations, including near ties.
    short, long = [p >= v[:, None] - TOL for p in pred]
    count = short.sum(1) + long.sum(1)
    w = short.sum(1) / count
    r = ((short * truth[0]).sum(1) + (long * truth[1]).sum(1)) / count
    assert np.isfinite(v).all() and v.min() >= 0 and v.max() <= LIMIT + TOL
    out = {"independent_costs": separate_fees(a, x, b) + separate_fees(b, y, a)}
    for label, estimate, obs in (("two", a, x), ("four", b, y), ("joint", v, r)):
        out[label] = (estimate * obs - estimate**2 / 2) / LIMIT
        for c in [0, 5, 10, 15, 20]:
            act = estimate > c + TOL
            out[f"{label}_{c}"] = np.where(act, obs - c, 0)
            if label == "joint":
                out[f"short_{c}"] = 100 * act * w
                out[f"long_{c}"] = 100 * act * (1 - w)
                out[f"decline_{c}"] = 100 * (~act)
                np.testing.assert_allclose(
                    out[f"short_{c}"] + out[f"long_{c}"] + out[f"decline_{c}"], 100, atol=1e-9
                )
    # As a cross-check against the earlier compulsory four-hour experiment.
    out["four_use"] = 10 * y
    for target in ["two", "four"]:
        for suffix in ("", "_0", "_5"):
            out["gain_" + target + suffix] = out["joint" + suffix] - out[target + suffix]
    return out


def average(rows):
    return {key: np.mean([r[key] for r in rows], axis=0) for key in rows[0]}


def subset(results, idx):
    return {m: {k: v[idx] for k, v in vals.items()} for m, vals in results.items()}


def previous_duration(meta, results):
    """Choose one duration from past performance at the same series, excluding t-1.

    This comparison uses complete panels only. At each origin we average
    previously realised policy rewards across the three fits before choosing
    a duration. Both counterfactuals are observed under the simulation.
    """
    day = meta.day.to_numpy()
    idx = np.lexsort((day, meta.j.to_numpy()))
    groups = np.split(idx, np.flatnonzero(np.diff(meta.j.to_numpy()[idx])) + 1)
    for group in groups:
        t = day[group]
        assert (np.diff(t) > 0).all()
        end = np.searchsorted(t, t - 2, side="right")
        assert (t[end[end > 0] - 1] <= t[end > 0] - 2).all()
        for scores in results.values():
            for suffix in ("", "_0", "_5"):
                key = "gain_previous" + suffix
                if key not in scores:
                    scores[key] = np.full(len(meta), np.nan)
                a, b = [scores[j + suffix][group] for j in ("two", "four")]
                lead = np.r_[0.0, np.cumsum(a - b)][end]
                choice = np.where(lead > TOL, a, np.where(lead < -TOL, b, (a + b) / 2))
                scores[key][group] = scores["joint" + suffix][group] - choice


def summaries(meta, results, intervals):
    """Same paired exponential weights as score.summarize, shared across decisions."""
    ids, j = np.unique(meta.j.to_numpy(), return_inverse=True)
    b = pd.factorize(meta.b, sort=True)[0]
    c = pd.factorize(meta.groupby("j").cluster.first().reindex(ids))[0]
    s = len(ids)
    nb = b.max() + 1
    idx = b * s + j

    def table(v):
        return np.bincount(idx, weights=v, minlength=nb * s).reshape(nb, s)

    n = table(np.ones(len(meta)))
    w = np.random.default_rng(413).exponential(size=(3999, nb))
    wt = np.random.default_rng(1324).exponential(size=(len(w), c.max() + 1))[:, c]
    weights = (wt / wt.sum(1, keepdims=True)) / (w @ n)
    rows = []
    for name, scores in results.items():
        for metric, v in scores.items():
            assert np.isfinite(v).all()
            mean = (table(v).sum(0) / n.sum(0)).mean()
            row = dict(
                method=name,
                metric=metric,
                mean=mean,
                N=len(meta),
                series=s,
                clusters=len(set(c)),
                blocks=nb,
                days=meta.day.nunique(),
            )
            # Test the gain from flexibility within each method. For method
            # comparisons subtract the named method from the nested mixture.
            if metric.startswith("gain_"):
                delta = v
            elif metric in ("joint", "joint_5", "joint_0", "independent_costs"):
                delta = results["nested_mix"][metric] - v
            else:
                delta = None
            if delta is not None:
                z = table(delta)
                row["difference"] = (z.sum(0) / n.sum(0)).mean()
                if intervals:
                    draws = ((w @ z) * weights).sum(1)
                    row["low"], row["high"] = np.quantile(draws, [0.025, 0.975])
            rows.append(row)
        # A stronger reference can pick one duration per series in hindsight.
        # It uses the same forecast for starts and abstention as the joint rule.
        for suffix in ("", "_0", "_5"):
            a, b4 = [table(scores[key + suffix]) for key in ("gain_two", "gain_four")]
            diff = np.minimum(a.sum(0), b4.sum(0)) / n.sum(0)
            row = dict(
                method=name,
                metric="gain_site" + suffix,
                mean=diff.mean(),
                N=len(meta),
                series=s,
                clusters=len(set(c)),
                blocks=nb,
                days=meta.day.nunique(),
                difference=diff.mean(),
                positive_series=int((diff > TOL).sum()),
            )
            if intervals:
                # Select again within each weighted sample, conditional on the fits.
                draws = (np.minimum(w @ a, w @ b4) * weights).sum(1)
                row["low"], row["high"] = np.quantile(draws, [0.025, 0.975])
            rows.append(row)
    return pd.DataFrame(rows)


def save(domain, sample, meta, results):
    tab = summaries(meta, results, not domain.startswith("fev_"))
    means = tab.pivot(index="method", columns="metric", values="mean")
    if sample == "matched":
        path = OUT.parents[1] / "icml_trajectories"
        base = pd.read_csv(path / ("pathfm.csv" if domain == "nhs" else domain + ".csv"))
        checks = {
            "history": "whole_day",
            "nested_mix": "nested_three_half",
            "pathfm": "pathfm",
            "pathfm_mix": "pathfm_half",
            "pathfm_ranks": "pathfm_ranks",
            "pathfm_ranks_mix": "pathfm_ranks_half",
        }
        rows = base[(base.ref == "whole_day") & (base.metric == "four")].set_index("method")
    else:
        suffix = "_acute" if sample == "acute" else ""
        base = pd.read_csv(OUT / f"{domain}_{domain}_100_413-103-1709{suffix}.csv")
        rows = base[(base.ref == "history") & (base.metric == "four")].set_index("method")
        checks = {name: name for name in rows.index if name in results}
    for name, old in checks.items():
        np.testing.assert_allclose(
            means.loc[name, "four_use"],
            rows.loc[old, "mean"],
            atol=1e-5,
            rtol=0,
            err_msg=name + " four-hour check",
        )
    assert len(checks) >= 5
    print(domain, sample, len(meta), len(checks), "four-hour comparisons verified", flush=True)
    tab.to_csv(OUT / f"{domain}_budget_{sample}.csv", index=False)


def run(domain, root):
    meta = pd.read_csv(LOCAL / domain / "test/index.csv")
    raw = load(domain, "test", "y")
    truth = reductions(raw)
    # Recompute every realised reduction by changing the profile explicitly.
    for outcomes, k, d in zip(truth, WIDTH, POWER, strict=True):
        for start in range(T - k + 1):
            after = raw.copy()
            part = after[:, start : start + k]
            part[:] = np.maximum(0, part - d / 100)
            np.testing.assert_allclose(
                outcomes[:, start], 100 * (raw.max(1) - after.max(1)), atol=1e-9, rtol=0
            )
    print(domain, sum(a.size for a in truth), "actions verified", flush=True)
    daily = load(domain, "test", "daily")
    history = reductions(daily)
    results = {"history": evaluate(history, truth), "hindsight": evaluate(truth, truth)}
    # A timing-only forecast cannot price an action. Restrict its candidate
    # starts within each duration, then use history for ties, duration and cost.
    restricted = []
    for k, pred in zip(WIDTH, history, strict=True):
        prob = hits(daily, k)
        restricted.append(np.where(prob >= prob.max(1, keepdims=True) - 1e-12, pred, -1.0))
    results["timing_then_value"] = evaluate(restricted, truth)
    if domain == "nhs":
        morning = [np.where(np.arange(p.shape[1])[None, :] == 16, p, -1.0) for p in history]
        results["morning"] = evaluate(morning, truth)
    alt = reductions(load(domain, "test", "alt"))
    results["alt"] = evaluate(alt, truth)
    results["hist_mix"] = evaluate(mixture(alt, history), truth)
    if domain.startswith("fev_"):
        results["previous"] = evaluate(reductions(load(domain, "test", "alt")[:, -1]), truth)
        results["sorted"] = evaluate(reductions(np.sort(daily, axis=1)), truth)
        results["permuted"] = average(
            [
                evaluate(reductions(np.random.default_rng(s).permuted(daily, axis=1)), truth)
                for s in range(10)
            ]
        )
    if domain == "nhs":
        from budget_paths import clinical_alternatives

        for name, paths in clinical_alternatives().items():
            v = reductions(paths)
            results[name] = evaluate(v, truth)
            results[name + "_mix"] = evaluate(mixture(v, history), truth)
    x = load(domain, "test", "x")
    kinds = ["value", "nested"]
    if not domain.startswith("fev_"):
        kinds += ["separate", "survival"]
    for kind in kinds:
        plain, combined = [], []
        for seed in SEEDS:
            v = model_values(domain, kind, seed, x)
            plain.append(evaluate(v, truth))
            combined.append(evaluate(mixture(v, history), truth))
        results[kind] = average(plain)
        results[kind + "_mix"] = average(combined)
    for name, row in results.items():
        for metric in ("joint", "joint_5", "joint_0", "independent_costs"):
            assert np.all(results["hindsight"][metric] >= row[metric] - 1e-8), (name, metric)
    if not domain.startswith("fev_"):
        previous_duration(meta, results)
    save(domain, "full", meta, results)
    if domain == "nhs":
        mask = meta.acute.to_numpy()
        save(domain, "acute", meta[mask], subset(results, mask))
    if root is not None and not domain.startswith("fev_"):
        from budget_paths import path_inputs

        idx, draws = path_inputs(domain, root)
        matched = subset(results, idx)
        for scores in matched.values():
            for key in list(scores):
                if key.startswith("gain_previous"):
                    del scores[key]
        target, hist = [[arr[idx] for arr in source] for source in [truth, history]]
        for name, paths in draws.items():
            v = reductions(paths)
            matched[name] = evaluate(v, target)
            matched[name + "_mix"] = evaluate(mixture(v, hist), target)
        save(domain, "matched", meta.iloc[idx], matched)


if __name__ == "__main__":
    torch.set_num_threads(3)
    torch.set_num_interop_threads(1)
    run(domain, args.paths)
