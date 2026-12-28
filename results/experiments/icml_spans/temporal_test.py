"""Evaluate the frozen, refitted forecasts. No training or model selection here."""

import argparse
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("task", nargs="+")
    args = parser.parse_args()
    if len(args.task) > 1:
        for t in args.task:
            subprocess.run([sys.executable, "-Bu", __file__, t], check=True)
        sys.exit(0)
    task = args.task[0]
    os.environ["SPANS_SLOTS"] = str(
        np.load(Path(__file__).parent / "local" / task / "test/y.npy", mmap_mode="r").shape[1]
    )

import budget
import torch
from data import LOCAL, OUT, load
from optional import performance
from peak_spans import STEP, T, gap
from score import FOUR, K, band, integral, policy, span_cdf, wins
from temporal_selection import SEEDS, configure, encoder, folder, mix, prediction, values
from timing_policy import hits


def restore(source, row, seed, xt):
    ck = torch.load(
        folder(source) / f"refit_{row.loss}_{seed}.pt", map_location="cpu", weights_only=True
    )
    for k in ("loss", "width", "floor", "epoch"):
        assert ck[k] == getattr(row, k)
    assert ck["seed"] == seed and ck["n"] == row.training + row.embargo + row.validation
    net = encoder(row.loss, int(row.width), xt.shape[1])
    net.load_state_dict(ck["net"])
    x = ((torch.from_numpy(xt) - ck["mu"]) / ck["sd"]).clamp(-6, 6)
    return prediction(net, x, row.loss)


def comparisons(task, meta, results, block_days):
    """Common time weights, independent cluster weights. Paired, conditional on models."""
    sites, j = np.unique(meta.j, return_inverse=True)
    clusters = pd.factorize(meta.groupby("j").cluster.first().reindex(sites))[0]
    # Block origins differ between the three half-hourly panels.
    block_ids = meta.b if block_days == 14 else meta.day.to_numpy() // block_days
    b = pd.factorize(block_ids, sort=True)[0]

    def counts(v):
        return np.bincount(
            b * len(sites) + j, weights=v, minlength=(b.max() + 1) * len(sites)
        ).reshape(-1, len(sites))

    n = counts(None)
    t = np.random.default_rng(413).exponential(size=(3999, len(n)))
    w = np.random.default_rng(1324).exponential(size=(len(t), clusters.max() + 1))[:, clusters]
    weights = (w / w.sum(axis=1, keepdims=True)) / (t @ n)
    # Time draws are shared across series and cluster weights across all
    # series in one cluster. Pair at case level before selecting intervals.
    rows = []
    data = {}
    for name, r in results.items():
        data[name] = {}
        for metric, vals in r.items():
            assert np.isfinite(vals).all()
            z = counts(vals)
            data[name][metric] = (z.sum(0) / n.sum(0), ((t @ z) * weights).sum(1))

    def add(name, ref, metric, point, d, draws):
        low, high = np.quantile(draws, (0.025, 0.975))
        rows.append(
            dict(
                task=task,
                method=name,
                ref=ref,
                metric=metric,
                mean=point.mean(),
                ref_mean=point.mean() - d.mean(),
                diff=d.mean(),
                low=low,
                high=high,
                positive=(d > 1e-12).sum(),
                negative=(d < -1e-12).sum(),
                N=len(meta),
                series=len(sites),
                clusters=clusters.max() + 1,
                block_days=block_days,
                blocks=len(n),
            )
        )

    for name, r in data.items():
        for metric, (point, draws) in r.items():
            if metric.startswith("gain_"):
                add(name, "zero", metric, point, point, draws)
                continue
            for ref in (
                "history",
                "nested",
                "alternative",
                "direct",
                "separate",
                "fixed",
                "rank_choice",
                "hindsight",
            ):
                if metric in data.get(ref, {}):
                    val, sim = data[ref][metric]
                    add(name, ref, metric, point, point - val, draws - sim)
        # Compare with hindsight choice of one duration per series, using
        # this forecast for starts and abstention. Reselect in each draw.
        for suffix in ("", "_0", "_5"):
            if "gain_two" + suffix in r:
                a, b4 = [counts(results[name][key + suffix]) for key in ("gain_two", "gain_four")]
                d = np.minimum(a.sum(0), b4.sum(0)) / n.sum(0)
                draws = (np.minimum(t @ a, t @ b4) * weights).sum(1)
                add(name, "zero", "gain_site" + suffix, d, d, draws)
    return pd.DataFrame(rows)


def run(task):
    source = task
    rules = pd.read_csv(OUT / f"validation_choice_{source}.csv")
    assert set(rules.method) == {"direct", "separate", "nested", "alternative"}
    meta = pd.read_csv(LOCAL / task / "test/index.csv")
    raw = load(task, "test", "y")
    xt = load(task, "test", "x")
    truth = values(raw)
    dur = span_cdf(load(task, "test", "label"))
    g = gap(raw, FOUR)
    target = band(g)
    reward = budget.reductions(raw)

    def cache(name):
        with np.load(LOCAL / task / name) as f:
            p = {k: f[f"s{k}"] for k in K}
            return integral(p), f["dur"], p[FOUR]

    hist, hd, hgap = cache("ranks.npz")
    alt, ad, agap = cache("other.npz")
    exact = values(load(task, "test", "daily"))
    for k in K:
        np.testing.assert_allclose(hist[k], exact[k], atol=1.0e-10)

    def assess(v, fc=None, surv=None):
        out = policy(v, truth)
        for key, z in [("full", g >= 0.1), ("positive", g > 0)]:
            out[key] = 100 * wins(v[FOUR][:, 1], z)
        if fc is not None:
            out["duration"] = (24 / T) * (fc * fc - 2 * fc * dur + dur).sum(2).mean(1)
        if surv is not None:
            assert np.max(np.diff(surv, axis=1)) < 2.0e-5
            out["gap"] = 100 * STEP * (surv * surv - 2 * surv * target + target).sum(1).mean(1)
        pred = [
            d * np.clip(v[k][:, d // 5 - 1], 0, 1)
            for k, d in zip(budget.WIDTH, budget.POWER, strict=True)
        ]
        metrics = budget.evaluate(pred, reward)
        out["four_cost_average"] = metrics["four"]
        out.update({k: v for k, v in metrics.items() if k not in ("four", "four_use")})
        if T == 48:
            # Cost averaged within each of the nine settings. These units
            # differ from the common-cost joint duration comparison.
            extra = performance(v, truth)
            np.testing.assert_allclose(extra.pop("use"), out["nine"], atol=1e-7)
            out.update({"optional_" + k: val for k, val in extra.items()})
        return out

    results = {"history": assess(hist, hd, hgap), "other": assess(alt, ad, agap)}
    results["history_half"] = assess(mix(hist, alt, 0.5), 0.5 * (hd + ad), 0.5 * (hgap + agap))
    seedrows = []
    if T == 48:
        from compatibility import deficit, histlaw
        from peak_spans import B, H

        trajectories = load(task, "test", "daily")
        history_diff = np.concatenate(
            [np.diff(histlaw(trajectories[i : i + 256]), axis=1) for i in range(0, len(raw), 256)]
        )
        assert np.max(deficit(history_diff)) < 1e-6

    for rule in rules.itertuples():
        w = rule.weight
        if rule.method == "alternative":
            results[rule.method] = assess(
                mix(hist, alt, w), (1 - w) * hd + w * ad, (1 - w) * hgap + w * agap
            )
            continue
        scores, standalone = [], []
        for seed in SEEDS:
            v, p = restore(source, rule, seed, xt)
            fc = (1 - w) * hd + w * span_cdf(p) if p is not None else None
            pure_surv = surv = None
            if rule.method == "nested":
                z = v[FOUR] * np.arange(1, 5)[None, :, None]
                pure_surv = np.diff(z, axis=1, prepend=0.0)
                surv = (1 - w) * hgap + w * pure_surv
            one = assess(mix(hist, v, w), fc, surv)
            alone = assess(v, span_cdf(p) if p is not None else None, pure_surv)
            if T == 48 and p is not None:
                proba = p.astype(float)
                proba /= proba.sum(2, keepdims=True)
                dp = np.diff(proba[:, :, :-1].reshape(-1, B, H, T), axis=1)
                for metrics_row, change in ((alone, dp), (one, (1 - w) * history_diff + w * dp)):
                    violation = deficit(change).max(axis=1)
                    if rule.method == "nested":
                        assert violation.max() < 1e-5
                    metrics_row["incompatible"] = 100.0 * (violation > 0.01)
                del proba, dp
            standalone.append(alone)
            seedrows.append(
                dict(
                    task=task,
                    method=rule.method,
                    seed=seed,
                    **pd.DataFrame(one).groupby(meta.j).mean().mean().to_dict(),
                )
            )
            scores.append(one)
            del v, p
        results[rule.method] = budget.average(scores)
        results[rule.method + "_alone"] = budget.average(standalone)
    if T == 48:
        # Keep the compulsory four-hour capacity fraction separate from
        # the net return at uniform random cost (called four in budget.py).
        adaptive = {name: dict(obs, four=obs["four_cost_average"]) for name, obs in results.items()}
        budget.previous_duration(meta, adaptive)
        for name, obs in adaptive.items():
            for key in ("gain_previous_0", "gain_previous_5", "gain_previous"):
                results[name][key] = obs[key]
        from dispatch import threshold, uniform
        from temporal_selection import fit_indices

        # Each fixed schedule maximises average realised value in the
        # eligible training dates at this site under the respective menu.
        trained = pd.read_csv(LOCAL / task / "train/index.csv")
        ix = fit_indices(task, trained)
        train_truth = values(load(task, "train", "y")[ix])
        ids = trained.j.to_numpy()[ix]
        assert set(meta.j).issubset(set(ids))
        fixed = {
            k: np.stack(
                [
                    pd.DataFrame(z[:, i]).groupby(ids).mean().loc[meta.j].to_numpy()
                    for i in range(z.shape[1])
                ],
                axis=1,
            )
            for k, z in train_truth.items()
        }
        results["fixed"] = assess(fixed)
        if task in ("nhs", "electricity"):
            results["any_uniform"] = {"joint_0": uniform(raw)}
            results["threshold"] = {"joint_0": threshold(raw, 0.2)}

    # For equal probability of containing the peak, compare random starts
    # and tie resolution by expected reduction. Ties are shared uniformly.
    paths = load(task, "test", "daily")
    timing, ties = {}, {}
    for k in K:
        q = hits(paths, k)
        timing[k] = np.broadcast_to(q[:, None, :], hist[k].shape)
        mask = np.isclose(q, q.max(1, keepdims=True), rtol=0, atol=1e-12)
        ties[k] = np.where(mask[:, None, :], hist[k], -1.0)
    results["timing"] = policy(timing, truth)
    results["timing_value_ties"] = policy(ties, truth)
    results["hindsight"] = policy(truth, truth)
    for name, pred in (
        (
            "timing_value_ties",
            [d * ties[k][:, d // 5 - 1] for k, d in zip(budget.WIDTH, budget.POWER, strict=True)],
        ),
        ("hindsight", reward),
    ):
        z = budget.evaluate(pred, reward)
        results[name].update({k: v for k, v in z.items() if k not in ("four", "four_use")})
        results[name]["four_cost_average"] = z["four"]
    if "threshold" in results:
        assert np.all(results["threshold"]["joint_0"] >= results["any_uniform"]["joint_0"] - 1e-8)
        assert np.all(results["any_uniform"]["joint_0"] >= results["hindsight"]["joint_0"] - 1e-8)
    if task == "nhs":
        results["morning"] = dict(four=10 * reward[1][:, 16], full=100 * (reward[1][:, 16] >= 10))
        if (LOCAL / task / "rank_choice.npz").exists():
            with np.load(LOCAL / task / "rank_choice.npz") as f:
                results["rank_choice"] = {
                    k: f[k]
                    for k in ("duration", "nine", "gap", "four", "joint", "joint_0", "joint_5")
                }
    if task in ("electricity", "redset") and (OUT / "validation_choice_nhs.csv").exists():
        # No fitting, local scaling or selection with the public test panels.
        clinical = pd.read_csv(OUT / "validation_choice_nhs.csv")
        spec = next(clinical[clinical.method == "nested"].itertuples())
        if all((folder("nhs") / f"refit_nested_{seed}.pt").is_file() for seed in SEEDS):
            transfer = []
            for seed in SEEDS:
                v, p = restore("nhs", spec, seed, xt)
                z = v[FOUR] * np.arange(1, 5)[None, :, None]
                surv = np.diff(z, axis=1, prepend=0.0)
                w = spec.weight
                transfer.append(
                    assess(
                        mix(hist, v, w), (1 - w) * hd + w * span_cdf(p), (1 - w) * hgap + w * surv
                    )
                )
            results["transfer"] = budget.average(transfer)

    def save(name, x, r):
        primary = comparisons(name, x, r, 14)
        if name.startswith("fev_"):
            primary = pd.concat([primary, comparisons(name, x, r, 5)], ignore_index=True)
        primary.to_csv(OUT / f"selected_{name}.csv", index=False)
        show = primary.query('ref=="history" and block_days==14').pivot(
            index="method", columns="metric", values="mean"
        )
        print(
            name,
            show[["duration", "gap", "nine", "four", "joint_0", "joint_5"]].round(5),
            flush=True,
        )
        old = pd.read_csv(
            OUT
            / f"{source}_{source}_100_413-103-1709{'_acute' if name.endswith('_acute') else ''}.csv"
        )
        old = old.query('method=="history" and ref=="history"').set_index("metric")
        for metric in ("duration", "nine", "gap", "four"):
            assert abs(old.loc[metric, "mean"] - show.loc["history", metric]) < 1e-8
        if T == 48 and task == "nhs":
            check = pd.read_csv(OUT / f"dispatch_{source}.csv")
            sub = "acute" if name.endswith("_acute") else "full"
            for metric, setting in [("joint_0", "either"), ("four", "four_use")]:
                ref = check[
                    (check["sample"] == sub)
                    & (check.method == "history")
                    & (check.reference == "site_fixed")
                    & (check.setting == setting)
                ]
                np.testing.assert_allclose(
                    show.loc["fixed", metric], ref["ref_mean"].item(), atol=1e-9
                )

    save(task, meta, results)
    if task == "nhs":
        mask = meta.acute.to_numpy()
        save("nhs_acute", meta[mask], budget.subset(results, mask))
    pd.DataFrame(seedrows).to_csv(OUT / f"selected_seeds_{task}.csv", index=False)


if __name__ == "__main__":
    configure()
    run(task)
