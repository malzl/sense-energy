"""Recompute paired differences on the five 24-hour tasks in the main table.

Run after fev_peaks.py and fev_control.py. No models are refitted and no source
files are written. We resample series and common date blocks within each task,
conditional on the three fits and ten permutations. Blocks start at the first
forecast origin and are indexed by elapsed days, including gaps across series.
"""

import argparse
import io
import os
import subprocess
import sys

import numpy as np
import pandas as pd
from benchmark_tables import OUT, TASKS

DOMAINS = tuple(TASKS)[:5]
CONTRASTS = (
    ("history", "shuffled"),
    ("history", "timing"),
    ("history", "timing_value_ties"),
    ("nested_mix", "history"),
    ("value_mix", "history"),
    ("nested_mix", "value_mix"),
    ("nested_mix", "alt"),
    ("nested", "history"),
)


def outcomes(domain, meta):
    from data import LOCAL, load
    from fit import predict
    from peak_spans import STEP, B, H, T, gap
    from score import FOUR, SEEDS, K, band, from_span, integral, mix, policy, span_cdf
    from timing_policy import hits

    obs = load(domain, "test", "y")
    paths = load(domain, "test", "daily")
    x = load(domain, "test", "x")
    n = len(meta)
    assert paths.shape == (n, 28, T) and obs.shape == (n, T)
    counts = meta.groupby("j").size()
    assert (counts == counts.iloc[0]).all()
    assert (meta.j == meta.cluster).all()
    np.testing.assert_array_equal(meta.b, meta.day // 14)
    labels = span_cdf(load(domain, "test", "label"))
    gaps = band(gap(obs, FOUR))
    truth = {
        k: np.minimum(gap(obs, k)[:, None, :] / (STEP * np.arange(1, B + 1)[None, :, None]), 1)
        for k in K
    }

    def usage(v):
        return {"nine": policy(v, truth)["nine"]}

    def scores(f, p):
        g = p[FOUR]
        return dict(
            duration=(24 / T) * (f * f - 2 * f * labels + labels).sum(2).mean(1),
            gap=100 * STEP * (g * g - 2 * g * gaps + gaps).sum(1).mean(1),
            **usage(integral(p)),
        )

    def historical(file):
        with np.load(LOCAL / domain / file) as z:
            p = {k: z["s" + str(k)] for k in K}
            return z["dur"], p

    f, p = historical("ranks.npz")
    value = integral(p)
    out = {"history": scores(f, p), "alt": scores(*historical("other.npz"))}
    native = pd.read_csv(OUT / (domain + "_marginals.csv")).set_index(["method", "seed"])

    # Use the same permutation over the full case array as fev_control.py.
    ranks = np.sort(paths, axis=1)
    draws = []
    for seed in range(10):
        shuffled = np.random.default_rng(seed).permuted(paths, axis=1)
        np.testing.assert_array_equal(np.sort(shuffled, axis=1), ranks)
        z = {}
        for k in K:
            g = gap(shuffled, k)
            z[k] = np.stack([np.clip(g / STEP - i, 0, 1).mean(1) for i in range(B)], axis=1)
        result = usage(integral(z))["nine"]
        np.testing.assert_allclose(
            result.mean(), native.loc[("permuted", seed), "nine"], atol=1e-10, rtol=0
        )
        draws.append(result)
    out["shuffled"] = {"nine": np.mean(draws, axis=0)}
    np.testing.assert_allclose(
        out["history"]["nine"].mean(), native.loc[("history", 0), "nine"], atol=1.0e-10, rtol=0
    )

    timing, ties = {}, {}
    for k in K:
        q = hits(paths, k)
        timing[k] = np.broadcast_to(q[:, None, :], value[k].shape)
        mask = np.isclose(q, q.max(1, keepdims=True), rtol=0, atol=1e-12)
        ties[k] = np.where(mask[:, None, :], value[k], -1.0)
    out.update(timing=usage(timing), timing_value_ties=usage(ties))

    # Each fitted model acts separately. Average the resulting daily scores
    # across fits before computing paired differences and replicate weights.
    fitted = {"nested": [], "nested_mix": [], "value_mix": []}
    for seed in SEEDS:
        nested = predict(domain, "nested", seed, 100, x)
        fc = span_cdf(nested)
        pc = {k: from_span(nested, k) for k in K}
        fitted["nested"].append(scores(fc, pc))
        fitted["nested_mix"].append(scores(0.5 * (fc + f), mix(pc, p)))
        direct = predict(domain, "value", seed, 100, x).reshape(n, B, H, T)
        vc = {k: direct[:, :, k - 1, : T - k + 1] for k in K}
        fitted["value_mix"].append(usage(mix(vc, value)))
    for name, fits in fitted.items():
        out[name] = {m: np.mean([r[m] for r in fits], axis=0) for m in fits[0]}
    return out


def evaluate(domain):
    from data import LOCAL
    from score import summarize

    meta = pd.read_csv(LOCAL / domain / "test/index.csv")
    data = outcomes(domain, meta)
    lookup = ["method", "metric", "ref"]
    original = pd.read_csv(OUT / f"{domain}_{domain}_100_413-103-1709.csv").set_index(lookup)
    timing = pd.read_csv(OUT / f"{domain}_timing.csv").set_index(lookup)
    for name, values in data.items():
        for metric, cases in values.items():
            if name == "shuffled":
                continue  # Checked for each permutation separately.
            if name in ("timing", "timing_value_ties"):
                old = timing.loc[(name, "reduction", "history"), "mean"]
            else:
                old = original.loc[(name, metric, "history"), "mean"]
            mean = pd.Series(cases).groupby(meta.j).mean().mean()
            np.testing.assert_allclose(mean, old, rtol=0, atol=1e-7)

    rows = []
    for width in (14, 5):
        blocks = meta.assign(b=meta.day // width)
        for method, ref in CONTRASTS:
            # summarize() recognises the key 'history' as a reference column.
            # It uses 3,999 paired replicates and the same seeds as Appendix D.
            inputs = {"contrast": data[method], "history": data[ref]}
            z = summarize(blocks, inputs)
            for row in z[z.method == "contrast"].itertuples():
                keys = (method, row.metric, ref)
                if width == 14 and keys in original.index:
                    prev = original.loc[keys]
                    np.testing.assert_allclose(
                        [row.diff, row.low, row.high],
                        [prev["diff"], prev.low, prev.high],
                        rtol=0,
                        atol=1e-7,
                    )
                if width == 14 and ref in ("timing", "timing_value_ties"):
                    prev = timing.loc[(ref, "reduction", "history")]
                    np.testing.assert_allclose(
                        [row.diff, row.low, row.high],
                        [-prev["diff"], -prev.high, -prev.low],
                        rtol=0,
                        atol=1e-7,
                    )
                rows.append(
                    dict(
                        domain=domain,
                        block_days=width,
                        method=method,
                        ref=ref,
                        metric=row.metric,
                        mean=row.mean,
                        ref_mean=row.mean - row.diff,
                        diff=row.diff,
                        low=row.low,
                        high=row.high,
                        N=row.N,
                        series=row.series,
                        days=row.days,
                        blocks=row.blocks,
                    )
                )
    return pd.DataFrame(rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", choices=DOMAINS, help="print a single task to stdout")
    args = parser.parse_args()
    if args.task:
        # Horizons are fixed when the model modules are imported.
        from fev_peaks import MANIFEST

        task = args.task.removeprefix("fev_")
        os.environ["SPANS_SLOTS"] = str(MANIFEST["tasks"][task]["config"]["horizon"])
        import torch

        torch.set_num_threads(3)
        torch.set_num_interop_threads(1)
        evaluate(args.task).to_csv(sys.stdout, index=False)
    else:
        results = []
        for domain in DOMAINS:
            text = subprocess.check_output(
                [sys.executable, "-B", __file__, "--task", domain], text=True
            )
            data = pd.read_csv(io.StringIO(text), float_precision="round_trip")
            results.append(data)
            print(data.query("ref == 'shuffled'").round(5).to_string(index=False), flush=True)
        pd.concat(results, ignore_index=True).to_csv(OUT / "fev_intervals.csv", index=False)
