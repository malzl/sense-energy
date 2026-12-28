"""Vary the number of labelled profiles on the three half-hourly panels.

After the standard fits and historical forecasts, run e.g.
python -B sample_efficiency.py redset electricity
The nhs argument requires the restricted case arrays. The program can also
train missing models from prepared arrays. Use a fresh extraction if these
arrays have changed. No forecasts, identifiers or weights enter the summaries.
"""

import argparse
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
import score
import torch
from data import LOCAL, OUT, load
from fit import fit, model_file
from peak_spans import T

DOMAINS = ("redset", "electricity", "nhs")
FRACTIONS = (10, 30, 100)
MODELS = ("nested", "separate", "value", "length", "survival")
METRICS = ("nine", "duration", "gap")


def prepare_fits(domain, fraction):
    """Verify that every model uses the same subset and standardisation."""
    x = load(domain, "train", "x")
    n = len(x) * fraction // 100
    selected = np.sort(np.random.default_rng(42).permutation(len(x))[:n])
    subset = torch.from_numpy(x[selected])
    mean = subset.mean((0, 2), keepdims=True)
    scale = subset.std((0, 2), keepdims=True).clamp(min=0.1)
    for seed in score.SEEDS:
        for kind in MODELS:
            path = model_file(domain, kind, seed, fraction)
            if not path.exists():
                fit(domain, kind, seed, fraction)
            saved = torch.load(path, map_location="cpu", weights_only=True)
            assert (saved["seed"], saved["kind"], saved["frac"], saved["n"]) == (
                seed,
                kind,
                fraction,
                n,
            )
            torch.testing.assert_close(saved["mu"], mean)
            torch.testing.assert_close(saved["sd"], scale)
    return n


def evaluate(domain, fraction):
    """Use the original decisions and CRPS code without replacing the main tables."""
    original = score.OUT
    with TemporaryDirectory(dir=LOCAL) as scratch:
        try:
            score.OUT = Path(scratch)
            scores = score.evaluate(domain, frac=fraction, methods=MODELS)
            seed_scores = pd.read_csv(next(Path(scratch).glob("*_seeds.csv")))
        finally:
            score.OUT = original
    return {
        model: {m: vals[m] for m in METRICS if m in vals}
        for model, vals in scores.items()
        if model in ("history", "hist_mix") or model.removesuffix("_mix") in MODELS
    }, seed_scores[["method", "seed", *METRICS]]


def contrast(meta, estimates, reference):
    """Paired differences against one reference using the original block weights."""
    targets = {k: v for k, v in estimates.items() if k != reference}
    # score.summarize supports a fixed set of reference names. Pass the
    # comparator as history and restore its real name after summarisation.
    by_name = {"history": estimates[reference]}
    by_name.update({"estimate_" + k: v for k, v in targets.items()})
    summary = score.summarize(meta, by_name)
    summary = summary[summary.method != "history"].copy()
    summary["method"] = summary.method.str.removeprefix("estimate_")
    summary["ref"] = reference
    return summary


def run(domain):
    assert T == 48
    score.history(domain)
    meta = pd.read_csv(LOCAL / domain / "test" / "index.csv")
    counts = {frac: prepare_fits(domain, frac) for frac in FRACTIONS}
    results = {}
    seeds = []
    rows = []
    for frac, n in counts.items():
        results[frac], seed_scores = evaluate(domain, frac)
        seeds.append(seed_scores.assign(fraction=frac, profiles=n))
        for ref in (
            "history",
            "hist_mix",
            "value",
            "value_mix",
            "separate",
            "separate_mix",
            "length",
            "length_mix",
            "survival",
            "survival_mix",
        ):
            subset = (
                results[frac]
                if ref == "history"
                else {name: results[frac][name] for name in (ref, "nested", "nested_mix")}
            )
            rows.append(
                contrast(meta, subset, ref).assign(fraction=frac, profiles=n, statistic="level")
            )
    # A relative gain with few labels need not be larger than with all
    # labels. Compute that interaction on the same series and days.
    full = results[100]
    for frac in (10, 30):
        limited = results[frac]
        for name in ("history", "hist_mix"):
            for metric in limited[name]:
                np.testing.assert_array_equal(limited[name][metric], full[name][metric])
        delta = {
            name: {m: values[m] - full[name][m] for m in values} for name, values in limited.items()
        }
        for ref in ("value", "value_mix", "separate", "separate_mix", "length", "length_mix"):
            method = "nested_mix" if ref.endswith("_mix") else "nested"
            rows.append(
                contrast(meta, {k: delta[k] for k in (method, ref)}, ref).assign(
                    fraction=frac, profiles=counts[frac], statistic="change_from_full"
                )
            )
    seed_frame = pd.concat(seeds, ignore_index=True)
    summary = pd.concat(rows, ignore_index=True)
    means = summary.query("statistic == 'level' and ref == 'history' and method != 'hist_mix'")
    for row in means.itertuples():
        selected = seed_frame[
            (seed_frame.fraction == row.fraction) & (seed_frame.method == row.method)
        ]
        assert set(selected.seed) == set(score.SEEDS)
        np.testing.assert_allclose(selected[row.metric].mean(), row.mean, atol=1e-6, rtol=0)
    stem = OUT / f"sample_efficiency_{domain}"
    seed_frame.to_csv(str(stem) + "_seeds.csv", index=False)
    summary.to_csv(stem.with_suffix(".csv"), index=False)
    print(domain, means.pivot(index=["method", "fraction"], columns="metric", values="mean"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("domains", nargs="+", choices=DOMAINS)
    args = parser.parse_args()
    torch.set_num_threads(3)
    torch.set_num_interop_threads(1)
    for panel in args.domains:
        run(panel)
